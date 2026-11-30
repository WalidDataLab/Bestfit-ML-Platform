"""Author, institution and project identity shown across the application."""
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
UNIVERSITY_LOGO = ASSETS / "univ_lyon3_logo.png"

APP_NAME = "BestFit ML Platform"
TAGLINE = "Let your models compete. Keep the one that truly fits your data."
SUBTITLE = ("Upload a dataset and the platform benchmarks every suitable algorithm on quality, speed, memory "
            "and size, explains why one model wins, and deploys it for predictions in a few clicks.")

AUTHOR = "Walid Najjar"
AUTHOR_URL = "https://www.linkedin.com/in/walidnajjarr/"
PROGRAM = "Master 2 HSIM"
PROGRAM_FULL = "Human & System Intelligence for Management"
SCHOOL = "IAE Lyon"
UNIVERSITY = "Université Jean Moulin Lyon 3"
LICENSE = "MIT"
YEAR = 2026
ACADEMIC_YEAR = "2026–2027"

PROFESSORS = [
    ("GHEDIRA GUEGAN Ons Chirine", "https://iae.univ-lyon3.fr/ghedira-guegan-ons-chirine"),
    ("Fuchs Beatrice", "https://www.linkedin.com/in/b%C3%A9atrice-fuchs-08965722/"),
    ("Nihel Kaboubi", "https://www.linkedin.com/in/nihel-kaboubi-phd-4247aa142/"),
]
