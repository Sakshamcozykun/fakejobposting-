"""Flask entrypoint for local development and Vercel/Render deployment.

The application itself is built by ``fraud_detector.api.create_app``; this
module only exposes the ``app`` object expected by WSGI servers.
"""

from fraud_detector.api import create_app

app = create_app()

if __name__ == '__main__':
    app.run(debug=True, port=5000)
