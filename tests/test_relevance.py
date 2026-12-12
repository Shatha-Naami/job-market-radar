import pytest

from job_market_radar.relevance import is_core_ml_role


@pytest.mark.parametrize("title", [
    "Senior AI Engineer",
    "Lead Machine Learning Engineer - €7.087 - €9.449 Per Maand",
    "(Senior) Data Scientist Customer Analytics (m/w/d)",
    "MLOps Engineer (CDI)",
    "Principal Applied Scientist - Robotics",
    "Research Engineer, Machine Learning",
    "STAGE - Ingénieur IA - Inversion des mesures satellitaires de CO₂ - F/H",
    "Head of ML / Head of Quant Research (Crypto Trading)",
    "Senior AI Platform Engineer - Knowledge & Reasoning",
    "AI/ML Engineer, London",
])
def test_core_roles_are_kept(title):
    assert is_core_ml_role(title)


@pytest.mark.parametrize("title", [
    "AI Product Manager, Monk",                              # AI is the domain, role is PM
    "Product Engineer - AI Stockbroking",
    "Senior Golang Engineer - Gen AI Platforms - Citi",
    "Site Reliability Engineer III - AI & Corporate Risk Tech",
    "Operations Research Scientist",
    "KI Prompt Engineer/AI Consultant (m/w/d) – 100% remote",  # course ad
    "Trainee Ai Engineer",                                     # course ad
    "Head Barista",
    "",
    None,
])
def test_non_core_roles_are_dropped(title):
    assert not is_core_ml_role(title)