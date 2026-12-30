{
  description = "Tecnical_test_RAG_LK_2024";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [ python312 uv poetry python312Packages.jupyterlab git ];
        shellHook = ''
          export LD_LIBRARY_PATH=${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH
          export POETRY_VIRTUALENVS_IN_PROJECT=1
          export UV_PYTHON_DOWNLOADS=never UV_PYTHON=python3.12
        '';
      };
    };
}
