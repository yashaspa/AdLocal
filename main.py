"""
AdLocal - Convenience launcher for the web server.

This is a shortcut to start the AdLocal web server.
Equivalent to: python -m adlocal.web.server
"""

from adlocal.web.server import start

if __name__ == "__main__":
    start()
