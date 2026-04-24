{
  pkgs ? import <nixpkgs> { },
}:
pkgs.mkShell {
	packages = [
    pkgs.python3
		pkgs.python3Packages.venvShellHook
    (pkgs.python313.withPackages (
      ps: with ps; [
        pip
        notebook
        pynvim
        ipykernel
        jupyter-client
      ]
    ))
	];

  shellHook = ''
			export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
			alias v=nvim
			if [[ ! -d venv ]]; then
				python -m venv venv
				./venv/bin/pip install -r requirements.txt
			fi
			source venv/bin/activate
  '';

}
