{
  description = "Neuromorphic Intermediate Representation reference implementation";
  inputs = {
    nixpkgs.url = "nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };
  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let pkgs = nixpkgs.legacyPackages.${system};
      in {
        devShells.default =
          let
            pythonPackages = pkgs.python3Packages;
            # Wrapped, not added directly: pkgs.pre-commit propagates nixpkgs'
            # pytest onto PYTHONPATH, which shadows the venv's pytest and breaks
            # its console script. The wrapper exposes only the executable.
            pre-commit = pkgs.writeShellScriptBin "pre-commit" ''
              exec ${pkgs.pre-commit}/bin/pre-commit "$@"
            '';
          in pkgs.mkShell rec {
            name = "impurePythonEnv";
            venvDir = "./.venv";
            buildInputs = [
              pythonPackages.python
              pythonPackages.venvShellHook
              # Load-bearing: the PyPI numpy/h5py wheels in .venv need
              # libstdc++.so.6, which is absent from the pure shell. These nix
              # builds supply working C extensions and shadow the venv copies.
              pythonPackages.numpy
              pythonPackages.h5py
              pkgs.nodejs_24
              pkgs.uv
              pre-commit
              pkgs.autoPatchelfHook
            ];
            postVenvCreation = ''
              unset SOURCE_DATE_EPOCH
              uv pip install --group dev
              uv pip install -r docs/requirements.txt
            '';
            postShellHook = ''
              unset SOURCE_DATE_EPOCH
              if [ -d .git ] && [ ! -f .git/hooks/pre-commit ]; then
                pre-commit install
              fi
            '';
          };
      }
    );
}
