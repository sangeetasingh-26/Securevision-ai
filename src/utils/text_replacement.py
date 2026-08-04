import random
from faker import Faker

fake = Faker("en_IN")


def random_name():
    """Generate a random Indian name."""
    return fake.name()


def random_dob():
    """Generate DOB in DD/MM/YYYY format."""
    year = random.randint(1960, 2005)
    month = random.randint(1, 12)
    day = random.randint(1, 28)

    return f"{day:02d}/{month:02d}/{year}"


def random_gender():
    return random.choice([
        "Male",
        "Female"
    ])


def random_aadhaar():
    return (
        f"{random.randint(1000,9999)} "
        f"{random.randint(1000,9999)} "
        f"{random.randint(1000,9999)}"
    )