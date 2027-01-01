import os

import mysql.connector as SQLC
# login to database
database_config = SQLC.connect(
    host = os.getenv("ATM_DB_HOST", "localhost"),
    user = os.getenv("ATM_DB_USER", "root"),
    password = os.environ["ATM_DB_PASSWORD"],
    database = "bank"

)
# creating cursor object
cursor = database_config.cursor()
# print(cursor,database_config)