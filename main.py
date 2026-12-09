"""Startet die ReCOINizer-Webanwendung (Standard: http://127.0.0.1:5000)."""
import config
from app import app


def main():
    app.run(host=config.HOST, port=config.PORT, debug=False)

 
if __name__ == "__main__":
    main()
