"""Step 6: rewrite the artifact paths in mlflow.db as paths relative to the repo.

MLflow saves absolute paths (e.g. /home/me/cep-surrogates/mlruns/...), which do
not exist on another computer. After this step `mlflow ui` works from the repo
folder wherever it is cloned. Metrics and parameters are not touched.
"""
import sqlite3

from cepsur import config as C

root = str(C.ROOT) + "/"
con = sqlite3.connect(C.ROOT / "mlflow.db")
n = 0
for table, col in (("experiments", "artifact_location"), ("runs", "artifact_uri")):
    for rowid, v in con.execute(f"select rowid, {col} from {table}").fetchall():
        if v and root in v:
            new = v.replace("file://" + root, "./").replace(root, "./")
            con.execute(f"update {table} set {col} = ? where rowid = ?", (new, rowid))
            n += 1
con.commit()
con.close()
print(f"{n} paths made relative")
