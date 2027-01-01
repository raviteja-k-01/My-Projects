# ATM System

A banking web app in Python and Flask with a MySQL database. Supports registration, login, balance, deposits, withdrawals, transfers and mini statements.

## Settings

Set these environment variables before starting the app:

| Variable | Purpose |
| --- | --- |
| `ATM_DB_PASSWORD` | MySQL password (required) |
| `ATM_SECRET_KEY` | Flask session secret, any long random text (required) |
| `ATM_DB_HOST` | Defaults to `localhost` |
| `ATM_DB_USER` | Defaults to `root` |

## Run

Create an empty MySQL database named `bank`. The app creates its tables on start.

```bash
pip install flask mysql-connector-python
python app.py
```

This is a practice project and is not built for real banking use.
