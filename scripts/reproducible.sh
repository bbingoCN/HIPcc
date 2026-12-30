#!/usr/bin/env bash
# Compiles the same files several times and lists objects that are not the same every time.
# usage: reproducible.sh [times] [hip-cc options and files...]   default: 3 times, Lua, SQLite and mbedTLS
cd "$(dirname "$0")/.." || exit 1
n=${1:-3}; shift; G="${HIP_CC:-./build/hip-cc}"; B=benchmarks; d=$(mktemp -d); trap 'rm -rf "$d"' EXIT; bad=0
check() {
    for i in $(seq "$n"); do mkdir -p "$d/$i"; timeout 60 "$G" --outdir "$d/$i" "$@" > "$d/log" 2>&1 || { echo "compiler failed: $(tail -1 "$d/log")"; bad=1; return; }; done
    for o in "$d/1"/*.o; do
        k=$(for i in $(seq "$n"); do md5sum < "$d/$i/${o##*/}"; done | sort -u | wc -l)
        [ "$k" -eq 1 ] || { echo "$k versions: ${o##*/}"; bad=1; [ -n "$KEEP" ] && mkdir -p "$KEEP" && for i in $(seq "$n"); do cp "$d/$i/${o##*/}" "$KEEP/$i.${o##*/}"; done; }
    done
    rm -rf "${d:?}"/[0-9]*
}
if [ $# -gt 0 ]; then check "$@"; else
    check -I$B/lua-5.4.7/src -DLUA_USE_POSIX $B/lua-5.4.7/src/*.c
    check $B/sqlite-amalgamation-*/sqlite3.c
    check -I$B/mbedtls-2.28.9/include $B/mbedtls-2.28.9/library/*.c
fi
[ $bad -eq 0 ] && echo "all objects are the same every time"; exit $bad
