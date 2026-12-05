#!/usr/bin/env bash
# BeamNG.Earth: start the world server with the recommended options.
# Run it, then start BeamNG.drive. Keep this terminal open while you play.
cd -- "$(dirname -- "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    # Use the requested game profile during first-time setup too.
    args=("$@")
    install_args=()
    keep_mod=false
    for ((i = 0; i < ${#args[@]}; i++)); do
        case ${args[i]} in
            --) break ;;
            -h|--help) exec python3 start.py --help ;;
            --user-dir)
                ((i + 1 < ${#args[@]})) && [[ ${args[i+1]} != -* ]] || exec python3 start.py "$@"
                install_args+=(--user-dir "${args[i+1]}")
                ((i += 1))
                ;;
            --user-dir=*|-y|--yes) install_args+=("${args[i]}") ;;
            --keep-mod) keep_mod=true ;;
        esac
    done
    if $keep_mod; then
        python3 -c 'import install; install.setup_venv(dry_run=False)' || exit 1
    else
        echo "The server is not installed yet. Running the installer first..."
        python3 install.py "${install_args[@]}" || exit 1
    fi
fi
exec .venv/bin/python start.py "$@"
