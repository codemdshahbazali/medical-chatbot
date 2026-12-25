"""Command line: build the indexes or ask a question."""

import argparse
import logging
import sys

import httpx

from medical_chatbot import config, models
from medical_chatbot.indexing.pipeline import ingest_documents
from medical_chatbot.services import build_services


def main() -> None:
    parser = argparse.ArgumentParser(prog="medical-chatbot")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "ingest", help="build the search indexes from the PDFs")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question", nargs="+")
    arguments = parser.parse_args()

    logging.basicConfig(format="%(message)s")
    logging.getLogger("medical_chatbot").setLevel(logging.INFO)
    settings = config.load_settings()

    if arguments.command == "ingest":
        count = ingest_documents(settings, models.create_embeddings(settings))
        print(f"{count} chunks ingested successfully.")
        return

    with httpx.Client() as http_client:
        services = build_services(settings, http_client)
        response = services.answer(" ".join(arguments.question))
    # Windows terminals may default to an encoding without medical symbols
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(response.answer)


if __name__ == "__main__":
    main()
