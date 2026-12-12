import os
import sys
import logging

from prometheus_client import start_http_server

logging.basicConfig(level=logging.INFO)
logger=logging.getLogger("Serve")

APP_DIR=os.path.abspath(os.path.dirname(__file__))

def main():
    try:
        port=int(os.getenv("METRICS_PORT","8000"))
        start_http_server(port)
        logger.info("Metrics server started on port %s",port)

        from streamlit.web import cli as stcli

        sys.argv=[
            "streamlit","run",os.path.join(APP_DIR,"app.py")
            ,"--server.address=0.0.0.0"
            ,"--server.port=8501",
            "--server.headless=true",
        ]
        sys.exit(stcli.main())
    except Exception as e:
        logger.error("Startup failed: %s",e)
        raise

if __name__=="__main__":
    main()