# Script PlatformIO (pre) : copie la politique C exportée par le dépôt dans src/ (fichiers générés, ignorés par Git).
import os
import shutil

Import("env")  # noqa: F821 (fourni par PlatformIO)

projet = env.subst("$PROJECT_DIR")  # noqa: F821
source = os.path.join(projet, "..", "resultats")
for nom in ("politique_amortie48.c", "politique_amortie48.h"):
    src = os.path.join(source, nom)
    dst = os.path.join(projet, "src", nom)
    if not os.path.exists(dst) or open(src, "rb").read() != open(dst, "rb").read():
        shutil.copy(src, dst)
        print("copié :", src, "->", dst)
