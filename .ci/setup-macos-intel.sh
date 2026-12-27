#!/bin/bash
#
# Dependencies of the Intel macOS jobs, from prebuilt files with a fixed
# version and checksum. Sourced by setup.sh, which provides COMPILER, TASK
# and 'retry'. CMake and GCC come with the runner image.

if [[ $TASK == "mpi" ]]; then
    # no prebuilt Open MPI is set up: programs built against the PyPI wheel's
    # did not load its libmpi when run
    echo "setup-macos-intel.sh: MPI is not provided on Intel macOS" >&2
    exit 1
fi

tools_dir="${HOME}/ci-tools"
mkdir -p "${tools_dir}"

# install a pinned wheel into its own virtual environment and link the given
# programs into /usr/local/bin
#
#   install_wheel <package> <version> <sha256> <program>...
install_wheel() {
    local package=$1 version=$2 sha256=$3
    shift 3
    local venv="${tools_dir}/${package}"
    python3 -m venv "${venv}"
    echo "${package}==${version} --hash=sha256:${sha256}" > "${venv}/requirements.txt"
    retry "${venv}/bin/pip" install --only-binary=:all: --require-hashes -r "${venv}/requirements.txt"
    local program
    for program in "$@"; do
        sudo ln -sf "${venv}/bin/${program}" "/usr/local/bin/${program}"
    done
}

if [[ $COMPILER == "clang" ]]; then
    # libomp from conda-forge, placed where CMakeLists.txt looks for Homebrew's
    package="llvm-openmp-23.1.7-h6158462_0"
    retry curl -fsSL -o "${tools_dir}/${package}.conda" \
        "https://conda.anaconda.org/conda-forge/osx-64/${package}.conda"
    echo "127c799086f485fb6d742cd15d6c0645b490d5ceb49da0a007a6822578f38fc1  ${tools_dir}/${package}.conda" \
        | shasum -a 256 -c -
    libomp_dir="$(brew --prefix)/opt/libomp"
    mkdir -p "${libomp_dir}"
    tar -xf "${tools_dir}/${package}.conda" -C "${tools_dir}" "pkg-${package}.tar.zst"
    tar -xf "${tools_dir}/pkg-${package}.tar.zst" -C "${libomp_dir}"
    # an absolute install name, like Homebrew's, so programs find it without an rpath
    install_name_tool -id "${libomp_dir}/lib/libomp.dylib" "${libomp_dir}/lib/libomp.dylib"
    codesign --force --sign - "${libomp_dir}/lib/libomp.dylib"
else  # gcc
    command -v gcc-14 g++-14
fi

if [[ $TASK == "swig" ]]; then
    install_wheel swig 4.5.1 \
        ffdde0c2ca9e35792c4416abb087029d559399aa897d362c2bcb77e80c4efc16 \
        swig
fi
