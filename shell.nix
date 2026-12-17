{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

(pkgs.buildFHSEnv {
  name = "zilot-env";
  targetPkgs = pkgs: (with pkgs; [
    python311
    python311Packages.pip
    python311Packages.virtualenv
    git
    which
    gcc
    gnumake
    cmake
    pkg-config
    zlib
    stdenv.cc.cc.lib
    glib
    libGL
    libGLU
    glfw
    glew
    freeglut
    mesa
    linuxPackages.nvidia_x11
    cudaPackages.cudatoolkit
    libxkbcommon
    wayland
    libx11
    libxcursor
    libxrandr
    libxinerama
    libxi
    libxext
  ]);
  profile = ''
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
    export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH
    if [ -d ".venv" ]; then
      source .venv/bin/activate
    fi
  '';
  runScript = "bash";
}).env
