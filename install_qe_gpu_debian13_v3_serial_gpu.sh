#!/usr/bin/env bash
# install_qe_gpu_debian13_v3_serial_gpu.sh
# Instalador automatizado de Quantum ESPRESSO con soporte GPU NVIDIA en Debian 13.
# Versión v3: compila primero en modo serial GPU para evitar problemas con el wrapper mpif90.
# Diseñado para compilar desde fuente usando NVIDIA HPC SDK + CUDA.

set -Eeuo pipefail

# =========================
# Parámetros editables
# También puedes sobreescribirlos como variables de entorno al ejecutar el script.
# =========================
QE_VERSION="${QE_VERSION:-7.5}"
QE_TAG="${QE_TAG:-qe-${QE_VERSION}}"
QE_GIT_URL="${QE_GIT_URL:-https://gitlab.com/QEF/q-e.git}"
QE_PREFIX="${QE_PREFIX:-/opt/quantum-espresso/qe-${QE_VERSION}-gpu}"
QE_TARGETS="${QE_TARGETS:-pw}"
# Para laptop/workstation de una GPU, el modo serial GPU evita problemas con wrappers MPI.
# Cambia a QE_DISABLE_PARALLEL=0 solo si ya tienes MPI/NVHPC probado.
QE_DISABLE_PARALLEL="${QE_DISABLE_PARALLEL:-1}"

NVHPC_VERSION="${NVHPC_VERSION:-24.5}"
NVHPC_INSTALL_DIR="${NVHPC_INSTALL_DIR:-/opt/nvidia/hpc_sdk}"
NVHPC_TARBALL_URL="${NVHPC_TARBALL_URL:-https://developer.download.nvidia.com/hpc-sdk/24.5/nvhpc_2024_245_Linux_x86_64_cuda_12.4.tar.gz}"
NVHPC_TARBALL_NAME="${NVHPC_TARBALL_NAME:-$(basename "$NVHPC_TARBALL_URL")}"
NVHPC_INSTALL_TYPE="${NVHPC_INSTALL_TYPE:-single}"
CUDA_RUNTIME="${CUDA_RUNTIME:-12.4}"
CUDA_MPI="${CUDA_MPI:-no}"

# Para RTX 40 / Ada, normalmente es 89. Si lo dejas en auto, intenta leerlo con nvidia-smi.
QE_CUDA_CC="${QE_CUDA_CC:-auto}"

BUILD_ROOT="${BUILD_ROOT:-/usr/local/src/qe-gpu-build}"
JOBS="${JOBS:-$(nproc)}"
RUN_TEST="${RUN_TEST:-1}"
KEEP_BUILD="${KEEP_BUILD:-1}"

LOG_DIR="${LOG_DIR:-/var/log/qe-gpu-install}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/install-qe-${QE_VERSION}-gpu.log}"

# =========================
# Utilidades
# =========================
log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"
}

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

need_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    fail "Ejecuta este script con sudo: sudo bash $0"
  fi
}

version_ge() {
  # version_ge 12.4 12.3 => true
  [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

make_dirs() {
  mkdir -p "$LOG_DIR" "$BUILD_ROOT"
  touch "$LOG_FILE"
}

check_debian() {
  if [[ -r /etc/os-release ]]; then
    # shellcheck source=/dev/null
    source /etc/os-release
    if [[ "${ID:-}" != "debian" ]]; then
      log "Aviso: este script fue pensado para Debian 13; sistema detectado: ${PRETTY_NAME:-desconocido}."
    fi
    if [[ "${VERSION_ID:-}" != "13" ]]; then
      log "Aviso: este script fue pensado para Debian 13; versión detectada: ${VERSION_ID:-desconocida}."
    fi
  fi
}

check_gpu_driver() {
  if ! command_exists nvidia-smi; then
    fail "No encuentro nvidia-smi. Instala primero el driver NVIDIA y verifica que la GPU funcione."
  fi

  log "GPU detectada:"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a "$LOG_FILE"

  local driver_cuda
  driver_cuda="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -n1)"

  if [[ -n "${driver_cuda}" ]]; then
    log "CUDA máximo reportado por el driver: ${driver_cuda}"
    if ! version_ge "$driver_cuda" "$CUDA_RUNTIME"; then
      fail "El driver reporta CUDA ${driver_cuda}, pero este script usará CUDA ${CUDA_RUNTIME}. Actualiza el driver o usa un NVHPC/CUDA compatible."
    fi
  else
    log "Aviso: no pude leer la versión CUDA máxima desde nvidia-smi; continuaré."
  fi
}

detect_cuda_cc() {
  if [[ "$QE_CUDA_CC" != "auto" ]]; then
    QE_CUDA_CC="${QE_CUDA_CC/./}"
    return
  fi

  local cc
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
  if [[ -n "$cc" ]]; then
    QE_CUDA_CC="${cc/./}"
    log "Compute capability detectada con nvidia-smi: ${cc} -> --with-cuda-cc=${QE_CUDA_CC}"
    return
  fi

  local gpu_name
  gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)"
  if echo "$gpu_name" | grep -Eq 'RTX 40|RTX 4060|RTX 4070|RTX 4080|RTX 4090|Ada'; then
    QE_CUDA_CC="89"
    log "No pude leer compute_cap, pero la GPU parece Ada/RTX 40; usaré --with-cuda-cc=89."
    return
  fi

  fail "No pude detectar la compute capability. Ejecuta de nuevo indicando, por ejemplo: QE_CUDA_CC=89 sudo -E bash $0"
}

install_apt_deps() {
  log "Instalando dependencias base de Debian..."
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential \
    ca-certificates \
    curl \
    wget \
    git \
    gawk \
    make \
    m4 \
    perl \
    python3 \
    pkg-config \
    libopenblas-dev \
    liblapack-dev \
    libfftw3-dev
}

install_nvhpc_if_needed() {
  local nvarch nvhpc_home
  nvarch="$(uname -s)_$(uname -m)"
  nvhpc_home="${NVHPC_INSTALL_DIR}/${nvarch}/${NVHPC_VERSION}"

  if [[ -x "${nvhpc_home}/compilers/bin/nvfortran" ]]; then
    log "NVIDIA HPC SDK ${NVHPC_VERSION} ya está instalado en ${nvhpc_home}; omito instalación."
    return
  fi

  log "Descargando NVIDIA HPC SDK ${NVHPC_VERSION} desde: ${NVHPC_TARBALL_URL}"
  cd "$BUILD_ROOT"
  if [[ ! -f "$NVHPC_TARBALL_NAME" ]]; then
    curl -fL --retry 3 -o "$NVHPC_TARBALL_NAME" "$NVHPC_TARBALL_URL"
  else
    log "Ya existe ${BUILD_ROOT}/${NVHPC_TARBALL_NAME}; reutilizando descarga."
  fi

  log "Descomprimiendo NVIDIA HPC SDK..."
  tar xzf "$NVHPC_TARBALL_NAME"

  local nvhpc_src_dir
  nvhpc_src_dir="$(find "$BUILD_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'nvhpc*' -printf '%f\n' | sort -V | tail -n1)"
  [[ -x "${BUILD_ROOT}/${nvhpc_src_dir}/install" ]] || fail "No encuentro el instalador de NVHPC en ${BUILD_ROOT}/${nvhpc_src_dir}/install"

  log "Instalando NVIDIA HPC SDK en modo silencioso (${NVHPC_INSTALL_TYPE})..."
  NVHPC_SILENT=true \
  NVHPC_INSTALL_DIR="$NVHPC_INSTALL_DIR" \
  NVHPC_INSTALL_TYPE="$NVHPC_INSTALL_TYPE" \
  NVHPC_DEFAULT_CUDA="$CUDA_RUNTIME" \
  "${BUILD_ROOT}/${nvhpc_src_dir}/install"

  [[ -x "${nvhpc_home}/compilers/bin/nvfortran" ]] || fail "La instalación de NVHPC terminó, pero no encuentro nvfortran."
}

setup_nvhpc_env() {
  export NVARCH="$(uname -s)_$(uname -m)"
  export NVCOMPILERS="$NVHPC_INSTALL_DIR"
  export NVHPC_HOME="${NVHPC_INSTALL_DIR}/${NVARCH}/${NVHPC_VERSION}"

  [[ -d "$NVHPC_HOME" ]] || fail "No existe NVHPC_HOME=${NVHPC_HOME}"

  local cuda_candidate_versioned cuda_candidate_default
  cuda_candidate_versioned="${NVHPC_HOME}/cuda/${CUDA_RUNTIME}"
  cuda_candidate_default="${NVHPC_HOME}/cuda"

  if [[ -d "$cuda_candidate_versioned" ]]; then
    export NVHPC_CUDA_HOME="$cuda_candidate_versioned"
  elif [[ -d "$cuda_candidate_default" ]]; then
    export NVHPC_CUDA_HOME="$cuda_candidate_default"
  else
    fail "No encuentro CUDA dentro de NVHPC: revisa ${NVHPC_HOME}/cuda"
  fi

  export PATH="${NVHPC_HOME}/compilers/bin:${NVHPC_HOME}/comm_libs/mpi/bin:${NVHPC_CUDA_HOME}/bin:${PATH}"
  export MANPATH="${NVHPC_HOME}/compilers/man:${NVHPC_HOME}/comm_libs/mpi/man:${MANPATH:-}"
  export LD_LIBRARY_PATH="${NVHPC_HOME}/compilers/lib:${NVHPC_HOME}/math_libs/lib64:${NVHPC_HOME}/comm_libs/mpi/lib:${NVHPC_CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

  command_exists nvfortran || fail "nvfortran no quedó en PATH."
  command_exists nvc || fail "nvc no quedó en PATH."
  command_exists nvc++ || fail "nvc++ no quedó en PATH."
  command_exists mpif90 || fail "mpif90 no quedó en PATH."

  log "nvfortran: $(command -v nvfortran)"
  log "mpif90:    $(command -v mpif90)"
  log "CUDA:     ${NVHPC_CUDA_HOME}"

  local cudafor_test cudafor_obj
  cudafor_test="$(mktemp /tmp/qe-cudafor-test.XXXXXX.f90)"
  cudafor_obj="${cudafor_test%.f90}.o"
  cat > "$cudafor_test" <<'EOF'
program test_cudafor
  use cudafor
  print *, "cudafor OK"
end program test_cudafor
EOF
  if ! nvfortran -cuda "-gpu=cuda${CUDA_RUNTIME}" -c "$cudafor_test" -o "$cudafor_obj" >>"$LOG_FILE" 2>&1; then
    fail "nvfortran no pudo compilar una prueba mínima con cudafor. Revisa NVHPC_CUDA_HOME=${NVHPC_CUDA_HOME} y ${LOG_FILE}"
  fi
  rm -f "$cudafor_test" "$cudafor_obj"
  log "Prueba cudafor OK con nvfortran -cuda -gpu=cuda${CUDA_RUNTIME}."
}

prepare_qe_source() {
  mkdir -p "$BUILD_ROOT"
  cd "$BUILD_ROOT"

  local src_dir="${BUILD_ROOT}/q-e-${QE_TAG}"
  if [[ -d "$src_dir/.git" ]]; then
    log "Fuente de Quantum ESPRESSO ya existe en ${src_dir}; actualizando referencia ${QE_TAG}."
    cd "$src_dir"
    git fetch --tags --depth 1 origin "$QE_TAG" || git fetch --tags origin
    git checkout "$QE_TAG"
  else
    log "Clonando Quantum ESPRESSO ${QE_TAG}..."
    git clone --depth 1 --branch "$QE_TAG" "$QE_GIT_URL" "$src_dir"
    cd "$src_dir"
  fi

  git submodule update --init --recursive || log "Aviso: submódulos no actualizados; continuaré si la fuente permite compilar."
  echo "$src_dir"
}

configure_qe() {
  local src_dir="$1"
  cd "$src_dir"

  log "Limpiando configuración previa de Quantum ESPRESSO..."
  make clean >/dev/null 2>&1 || true
  rm -f make.inc config.log

  local nvbin
  nvbin="${NVHPC_HOME}/compilers/bin"

  export F90="${nvbin}/nvfortran"
  export F77="${nvbin}/nvfortran"
  export FC="${nvbin}/nvfortran"
  export CC="${nvbin}/nvc"
  export CXX="${nvbin}/nvc++"

  # En modo serial GPU, evitamos el wrapper mpif90 porque el configure de QE puede
  # clasificarlo erróneamente como gfortran y fallar al probar cudafor.
  if [[ "$QE_DISABLE_PARALLEL" == "1" ]]; then
    export MPIF90="${nvbin}/nvfortran"
    export LD="${nvbin}/nvfortran"
  else
    export MPIF90="${NVHPC_HOME}/comm_libs/mpi/bin/mpif90"
    export LD="$MPIF90"
  fi

  export FFLAGS="-O3"
  export F90FLAGS="-O3 -Mpreprocess"
  export FFLAGS_NOOPT="-O0"
  export CFLAGS="-O3"
  export LDFLAGS=""

  log "Configurando Quantum ESPRESSO con GPU..."
  log "Compiladores: F90=${F90}; MPIF90=${MPIF90}; CC=${CC}"
  log "Opciones CUDA: --with-cuda=${NVHPC_CUDA_HOME} --with-cuda-runtime=${CUDA_RUNTIME} --with-cuda-cc=${QE_CUDA_CC} --with-cuda-mpi=${CUDA_MPI}"

  local configure_args=(
    --prefix="$QE_PREFIX"
    --with-cuda="$NVHPC_CUDA_HOME"
    --with-cuda-runtime="$CUDA_RUNTIME"
    --with-cuda-cc="$QE_CUDA_CC"
    --with-cuda-mpi="$CUDA_MPI"
    --with-scalapack=no
  )

  if [[ "$QE_DISABLE_PARALLEL" == "1" ]]; then
    configure_args+=(--disable-parallel)
    log "Modo seleccionado: serial GPU (--disable-parallel)."
  else
    log "Modo seleccionado: MPI GPU experimental."
  fi

  # Nota: no se usa --enable-openmp aquí. En NVHPC 24.5, el configure de QE 7.5 puede
  # generar -fopenmp, que es una bandera de GCC/GFortran y puede romper la prueba de cudafor.
  if ! ./configure "${configure_args[@]}" 2>&1 | tee -a "$LOG_FILE"; then
    fail "configure de Quantum ESPRESSO falló. Revisa ${src_dir}/config.log"
  fi

  [[ -f make.inc ]] || fail "configure terminó, pero no generó make.inc. Revisa ${src_dir}/config.log"

  if ! grep -Eq 'CUDA|cuda|GPU|NV|nvfortran|cudafor' make.inc config.log 2>/dev/null; then
    log "Aviso: no veo referencias CUDA claras en make.inc/config.log; revisa ${src_dir}/config.log si la compilación falla."
  fi
}

build_qe() {
  local src_dir="$1"
  cd "$src_dir"

  log "Compilando Quantum ESPRESSO targets: ${QE_TARGETS} con ${JOBS} hilos..."
  make -j "$JOBS" $QE_TARGETS 2>&1 | tee -a "$LOG_FILE"

  log "Instalando Quantum ESPRESSO en ${QE_PREFIX}..."
  if ! make install 2>&1 | tee -a "$LOG_FILE"; then
    log "make install falló o no está disponible; copiaré manualmente los ejecutables construidos."
    mkdir -p "${QE_PREFIX}/bin"
    find "${src_dir}/bin" -maxdepth 1 -type f -perm -111 -name "*.x" -exec cp -av {} "${QE_PREFIX}/bin/" \; 2>&1 | tee -a "$LOG_FILE"
  fi

  [[ -x "${QE_PREFIX}/bin/pw.x" ]] || fail "No encuentro ${QE_PREFIX}/bin/pw.x después de instalar."
}

write_environment_file() {
  log "Creando archivo de entorno /etc/profile.d/qe-gpu.sh"
  cat > /etc/profile.d/qe-gpu.sh <<ENVEOF
# Quantum ESPRESSO GPU + NVIDIA HPC SDK
export NVARCH=\$(uname -s)_\$(uname -m)
export NVCOMPILERS=${NVHPC_INSTALL_DIR}
export NVHPC_HOME=${NVHPC_INSTALL_DIR}/\${NVARCH}/${NVHPC_VERSION}
export NVHPC_CUDA_HOME=${NVHPC_CUDA_HOME}
export PATH=${QE_PREFIX}/bin:\${NVHPC_HOME}/compilers/bin:\${NVHPC_HOME}/comm_libs/mpi/bin:\${NVHPC_CUDA_HOME}/bin:\${PATH}
export LD_LIBRARY_PATH=\${NVHPC_HOME}/compilers/lib:\${NVHPC_HOME}/math_libs/lib64:\${NVHPC_HOME}/comm_libs/mpi/lib:\${NVHPC_CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}
export MANPATH=\${NVHPC_HOME}/compilers/man:\${NVHPC_HOME}/comm_libs/mpi/man:\${MANPATH:-}
ENVEOF
  chmod 0644 /etc/profile.d/qe-gpu.sh
}

run_basic_test() {
  if [[ "$RUN_TEST" != "1" ]]; then
    log "RUN_TEST=${RUN_TEST}; omito prueba básica."
    return
  fi

  log "Probando pw.x..."
  # shellcheck source=/dev/null
  source /etc/profile.d/qe-gpu.sh

  "${QE_PREFIX}/bin/pw.x" -h >/tmp/qe_pw_help.txt 2>&1 || true
  head -n 20 /tmp/qe_pw_help.txt | tee -a "$LOG_FILE"

  if [[ -x "${QE_PREFIX}/bin/pw.x" ]]; then
    log "pw.x existe y puede ejecutarse. Para confirmar uso de GPU, corre un cálculo SCF y revisa que aparezca: GPU acceleration is ACTIVE."
  fi
}

cleanup_build() {
  if [[ "$KEEP_BUILD" == "0" ]]; then
    log "Limpiando BUILD_ROOT=${BUILD_ROOT}"
    rm -rf "$BUILD_ROOT"
  else
    log "Conservé archivos de compilación en ${BUILD_ROOT}"
  fi
}

main() {
  need_root
  make_dirs
  log "Iniciando instalación de Quantum ESPRESSO GPU para Debian 13."
  check_debian
  check_gpu_driver
  detect_cuda_cc
  install_apt_deps
  install_nvhpc_if_needed
  setup_nvhpc_env

  local qe_src
  qe_src="$(prepare_qe_source | tail -n1)"
  configure_qe "$qe_src"
  build_qe "$qe_src"
  write_environment_file
  run_basic_test
  cleanup_build

  log "Instalación completada."
  log "Abre una nueva terminal o ejecuta: source /etc/profile.d/qe-gpu.sh"
  log "Verifica con: which pw.x && pw.x -h"
  log "Directorio instalado: ${QE_PREFIX}"
  log "Log completo: ${LOG_FILE}"
}

main "$@"
