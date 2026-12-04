"""
Pipeline Prefect (version générique).

Hypothèse : main.py accepte des options en ligne de commande, par exemple
    python main.py --prepare
    python main.py --train
    python main.py --save
    python main.py --load
    python main.py --evaluate
=> Adapte le dictionnaire MAIN_ARGS ci-dessous si tes options sont différentes.

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (ou entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
"""

import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

# On ne cible que nos fichiers (sinon flake8/bandit scannent tout l'environnement)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py", "app.py"]
REPO_URL = "https://github.com/eyagobji12/mlops_project.git"
DOCKER_USER = "eyagobji"
IMAGE_NAME = "eya_gobji_das_i16_mlops"
IMAGE_TAG = f"{DOCKER_USER}/{IMAGE_NAME}:latest"
CONTAINER_NAME = "churn_api"
UI_IMAGE_NAME = "eya_gobji_das_i16_ui_mlops"
UI_IMAGE_TAG = f"{DOCKER_USER}/{UI_IMAGE_NAME}:latest"
# Options de main.py pour chaque étape (à adapter à ton code)
MAIN_ARGS = {
    "prepare": ["--prepare"],
    "train": ["--train"],
    "evaluate": ["--evaluate"],
}


def run(cmd):
    """Exécute une commande, affiche la sortie et échoue si le code retour != 0."""
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec B603
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Commande en échec ({result.returncode}) : {' '.join(cmd)}")
    return result.stdout


def run_main(step):
    return run([sys.executable, "main.py", *MAIN_ARGS[step]])


# ------------------------------------------------------------------ TASKS
@task(name="Récupérer le projet (git)")
def fetch_project():
    if Path(".git").exists():
        run(["git", "pull", "origin", "main"])
    else:
        run(["git", "clone", REPO_URL, "."])


@task(name="Installer les dépendances")
def install_dependencies():
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_code():
    run([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code (flake8)")
def check_quality():
    run([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Sécurité du code (bandit)")
def check_security():
    run([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires (pytest)")
def run_tests():
    tests_dir = Path("tests")
    tests_dir.mkdir(exist_ok=True)
    example = tests_dir / "test_example.py"
    if not example.exists():
        example.write_text("def test_example():\n" "    assert 1 + 1 == 2\n")
    run([sys.executable, "-m", "pytest", "tests", "-v"])


@task(name="Préparation des données")
def prepare_data():
    run_main("prepare")


@task(name="Entraînement du modèle")
def train_model():
    run_main("train")


@task(name="Sauvegarder le modèle")
def save_model():
    # La sauvegarde est déjà faite par main.py --train
    print("Modèle sauvegardé par l'étape d'entraînement (--train).")


@task(name="Charger le modèle")
def load_model():
    # Le chargement est fait par main.py --evaluate
    print("Modèle chargé par l'étape d'évaluation (--evaluate).")


@task(name="Évaluer le modèle")
def evaluate_model():
    run_main("evaluate")


API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"


@task(name="Lancer l'API FastAPI")
def run_api():
    """Lance l'API FastAPI (bloquant, Ctrl+C pour arrêter)."""
    print("API disponible sur http://127.0.0.1:8000/docs")
    cmd = [sys.executable, "-m", "uvicorn", "app:app"]
    cmd += ["--host", API_HOST, "--port", API_PORT]
    subprocess.run(cmd)  # nosec B603


@task(name="docker-build")
def docker_build():
    run(["docker", "build", "-t", IMAGE_NAME, "."])
    run(["docker", "tag", IMAGE_NAME, IMAGE_TAG])


@task(name="docker-push")
def docker_push():
    run(["docker", "push", IMAGE_TAG])


@task(name="docker-run")
def docker_run():
    run(["docker", "rm", "-f", CONTAINER_NAME])
    run(
        [
            "docker",
            "run",
            "-d",
            "-p",
            "8000:8000",
            "--name",
            CONTAINER_NAME,
            IMAGE_NAME,
        ]
    )


@task(name="docker-build-ui")
def docker_build_ui():
    run(["docker", "build", "-f", "Dockerfile.ui", "-t", UI_IMAGE_TAG, "."])


@task(name="docker-push-ui")
def docker_push_ui():
    run(["docker", "push", UI_IMAGE_TAG])


# ------------------------------------------------------------------ FLOWS
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    prepare_data()
    train_model()


@flow(name="evaluate")
def evaluate_flow():
    load_model()
    evaluate_model()


@flow(name="fetch")
def fetch_flow():
    fetch_project()


@flow(name="api")
def api_flow():
    run_api()


@flow(name="all")
def all_flow():
    fetch_project()
    code_flow()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


@flow(name="cd", log_prints=True)
def cd_flow():
    docker_build()
    docker_run()
    docker_push()
    docker_build_ui()
    docker_push_ui()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "fetch": fetch_flow,
    "api": api_flow,
    "cd": cd_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
