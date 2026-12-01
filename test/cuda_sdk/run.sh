#!/usr/bin/env bash
# With a directory argument, consume every binary cubin in that directory.
# Without one, pair the tracked SDK example ELF dumps with their SASS.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${SLIFTER_ROOT:=$(cd "$here/../.." && pwd)}"
: "${LIFTER:=nvvm}"
source "$here/../common/run_common.sh"
shopt -s nullglob
if (( $# == 1 )) && [[ -d $1 ]]; then
    inputs=("$1"/*.cubin)
elif (( $# )); then
    inputs=("$@")
else
    inputs=("$here"/cubins/*.cubin "$here"/elf/*.elf)
fi
(( ${#inputs[@]} )) || { echo "No SDK inputs found" >&2; exit 1; }
dest=${CUDA_SDK_RESULTS:-$(mktemp -d)}
mkdir -p "$dest"
echo "Results: $(realpath "$dest")"
lift() (
    set -e
    input=$1
    base=$(basename "$input")
    out=$(mktemp -d "$dest/$base.XXXXXXXX")
    echo "$out" > "$dest/$base.latest"
    exec >"$out/lift.log" 2>&1
    set -x
    if [[ $input == *.cubin ]]; then
        sass="$out/input.sass"
        "$CUOBJDUMP" --dump-sass "$input" > "$sass"
    else
        name=${base%_sm90.elf}
        sass="$SLIFTER_ROOT/test/cuobjdump/$name/${base%.elf}.sass"
    fi
    python "$SLIFTER_ROOT/main.py" -i "$sass" "$input" -o "$out/module" --lifter "$LIFTER"
    "${LLVM_AS:-llvm-as}" "$out/module.ll" -o "$out/module.bc"
    "${OPT:-opt}" -passes=verify -disable-output "$out/module.bc"
    python "$here/check_definitions.py" "$sass" "$out/module.ll" "$LIFTER"
)
ok=0
for input in "${inputs[@]}"; do
    # Do not put the subshell in an if condition: Bash suppresses errexit
    # in all commands of a function used as a conditional.
    set +e
    lift "$input"
    rc=$?
    set -e
    base=$(basename "$input")
    if (( rc == 0 )); then
        echo "[lift OK] $base $(tail -1 "$(cat "$dest/$base.latest")/lift.log")"
        ((++ok))
    else
        echo "[LIFT-FAIL] $base rc=$rc $(cat "$dest/$base.latest")/lift.log" >&2
    fi
done
echo "$ok/${#inputs[@]} lifted and verified"
((ok == ${#inputs[@]}))
