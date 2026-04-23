{
  pkgs ? import <nixpkgs> { },
}:
pkgs.mkShell {
  buildInputs = [
    pkgs.python3
    (pkgs.python313.withPackages (
      ps: with ps; [
        notebook
        pynvim
				ipykernel
        jupyter-client
        jupyter-console
      ]
    ))
  ];
  shellHook = ''
    export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
    export JUPYTER_ALLOW_INSECURE_WRITES=1
  '';
  packages = [
    pkgs.python3
    (pkgs.python313.withPackages (
      ps: with ps; [
        notebook
        pynvim
				ipykernel
        jupyter-client
        jupyter-console
      ]
    ))
  ];
}
