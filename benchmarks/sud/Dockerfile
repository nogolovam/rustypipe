# Reference implementation for the UD <-> SUD conversion: Grew (OCaml) + the official
# conversion rules (github.com/surfacesyntacticud/conversions), both pinned.
# This image is the oracle: our Rust conversion must produce byte-identical output.
#
# Build:  docker build -t rustypipe-grew benchmarks/sud
# Run:    see benchmarks/sud/grew.sh

# OCaml >= 5.5: conll 1.20 (a grew dependency) uses String.drop_first (since 5.5).
FROM ocaml/opam:debian-12-ocaml-5.5

# Grew is not in the public opam repository but in its own (grew.fr/usage/install). The image's
# default repository is a frozen local copy: switch it to the live one for grew's dependencies.
# depext: opam installs grew's system dependencies through apt itself.
# Versions pinned: this is the oracle, and unpinned the image's old opam solver picks grew 1.13.
# (= what opam resolves for grew.1.21.0 on OCaml 5.5, 2026-12-12.)
RUN opam repo set-url default https://opam.ocaml.org \
 && opam repo add grew https://opam.grew.fr \
 && opam update -y \
 && opam install -y --confirm-level=unsafe-yes grew.1.21.0 grewlib.1.22.0 conll.1.20.2 \
 && opam clean -a -c -s --logs

# The conversion rules, pinned. Bump deliberately: every bump needs new reference outputs.
ARG CONVERSIONS_COMMIT=df5aca2a25e71dff30e41f457b3cb4620e442804
RUN git clone -q https://github.com/surfacesyntacticud/conversions.git /home/opam/conversions \
 && git -C /home/opam/conversions checkout -q ${CONVERSIONS_COMMIT}

WORKDIR /data
ENTRYPOINT ["opam", "exec", "--", "grew"]
