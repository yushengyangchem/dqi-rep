{
  pkgs ? import <nixpkgs> { },
}:

pkgs.mkShell {
  packages = with pkgs; [
    (texliveMedium.withPackages (
      ps: with ps; [
        orcidlink
      ]
    ))
    poppler-utils
    python3
    nixfmt
    prettier
  ];
}
