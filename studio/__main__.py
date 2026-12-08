import argparse
import signal
from .server import StudioServer

def main():
    parser = argparse.ArgumentParser(description="GRADIENT Studio local training laboratory")
    parser.add_argument("--port", type=int, default=8765)
    args=parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with StudioServer(args.port) as app:
        print(f"GRADIENT Studio: http://127.0.0.1:{app.server_port}", flush=True)
        try:
            app.serve_forever()
        except KeyboardInterrupt:
            pass

if __name__ == "__main__":
    main()
