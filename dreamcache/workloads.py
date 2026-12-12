"""Synthetic session workloads for DreamCache.

Every generator here is SYNTHETIC: hand-written distributions that imitate
the *shape* of real traffic (funnels, section browsing, API flows) so the
predictor has real structure to learn, plus one adversarial generator with
no structure at all. Nothing here is measured from a production system, and
benchmark numbers produced from these workloads must be labelled synthetic.

Each generator takes ``(seed, sessions)`` and returns ``list[list[key]]``:
one ordered list of request keys per session. Output is deterministic for a
given seed (``random.Random(seed)``; no global RNG state is touched).
"""

from __future__ import annotations

import random

__all__ = ["shopping", "browsing", "api_flow", "random_walk", "WORKLOADS"]


def _check(sessions: int) -> None:
    if sessions < 0:
        raise ValueError("sessions must be >= 0")


# --------------------------------------------------------------------------
# shopping: an e-commerce funnel.
#
# Distribution (per session):
#   /  ->  /category/<c>          c uniform over 4 categories
#       ->  /products/<id>        1-4 product views (geometric-ish: keep
#                                 browsing with p=0.55 after each view);
#                                 ids drawn from the category's 60 products
#                                 with popularity weights 1/rank (Zipf-like),
#                                 so a few products dominate.
#       ->  /cart                 with p=0.55 after product views
#       ->  /checkout             with p=0.70 given /cart
#       ->  /order/confirm        with p=0.85 given /checkout
#   Sessions that reach /cart sometimes bounce back to one more product
#   view first (p=0.20). Abandonment at every funnel step is the norm,
#   which is exactly the uncertainty the predictor must price in.
# --------------------------------------------------------------------------

_CATEGORIES = ("books", "games", "home", "tech")
_PRODUCTS_PER_CATEGORY = 60


def _product_id(category_index: int, rank: int) -> int:
    return category_index * _PRODUCTS_PER_CATEGORY + rank + 1


def shopping(seed: int, sessions: int) -> list[list[str]]:
    """Synthetic shopping-funnel sessions (see module notes above)."""
    _check(sessions)
    rng = random.Random(seed)
    weights = [1.0 / (rank + 1) for rank in range(_PRODUCTS_PER_CATEGORY)]
    out: list[list[str]] = []
    for _ in range(sessions):
        cat = rng.randrange(len(_CATEGORIES))
        session = ["/", f"/category/{_CATEGORIES[cat]}"]
        while True:
            rank = rng.choices(range(_PRODUCTS_PER_CATEGORY), weights)[0]
            session.append(f"/products/{_product_id(cat, rank)}")
            if rng.random() >= 0.55:
                break
        if rng.random() < 0.55:
            if rng.random() < 0.20:  # one last look before the cart
                rank = rng.choices(range(_PRODUCTS_PER_CATEGORY), weights)[0]
                session.append(f"/products/{_product_id(cat, rank)}")
            session.append("/cart")
            if rng.random() < 0.70:
                session.append("/checkout")
                if rng.random() < 0.85:
                    session.append("/order/confirm")
        out.append(session)
    return out


# --------------------------------------------------------------------------
# browsing: a news/content site.
#
# Distribution (per session):
#   /  ->  /section/<s>           s weighted: news .4, sport .25,
#                                 culture .2, science .15
#       ->  /articles/<id>        article ids from the section's pool of
#                                 60, popularity weights 1/rank.
#   After each article: next related article in same section p=0.50,
#   back to the section front p=0.20, jump to another section p=0.15,
#   home p=0.05, end session p=0.10. Hard cap 14 requests so sessions
#   stay finite. Structure is looser than shopping: more branching,
#   longer sessions, weaker funnel.
# --------------------------------------------------------------------------

_SECTIONS = ("news", "sport", "culture", "science")
_SECTION_WEIGHTS = (0.40, 0.25, 0.20, 0.15)
_ARTICLES_PER_SECTION = 60


def browsing(seed: int, sessions: int) -> list[list[str]]:
    """Synthetic content-browsing sessions (see module notes above)."""
    _check(sessions)
    rng = random.Random(seed)
    weights = [1.0 / (rank + 1) for rank in range(_ARTICLES_PER_SECTION)]

    def article(section_index: int) -> str:
        rank = rng.choices(range(_ARTICLES_PER_SECTION), weights)[0]
        return f"/articles/{section_index * _ARTICLES_PER_SECTION + rank + 1}"

    out: list[list[str]] = []
    for _ in range(sessions):
        section = rng.choices(range(len(_SECTIONS)), _SECTION_WEIGHTS)[0]
        session = ["/", f"/section/{_SECTIONS[section]}", article(section)]
        while len(session) < 14:
            roll = rng.random()
            if roll < 0.50:
                session.append(article(section))
            elif roll < 0.70:
                session.append(f"/section/{_SECTIONS[section]}")
                session.append(article(section))
            elif roll < 0.85:
                section = rng.choices(range(len(_SECTIONS)),
                                       _SECTION_WEIGHTS)[0]
                session.append(f"/section/{_SECTIONS[section]}")
                session.append(article(section))
            elif roll < 0.95:
                session.append("/")
                section = rng.choices(range(len(_SECTIONS)),
                                       _SECTION_WEIGHTS)[0]
                session.append(f"/section/{_SECTIONS[section]}")
                session.append(article(section))
            else:
                break
        out.append(session[:14])
    return out


# --------------------------------------------------------------------------
# api_flow: a JSON API client.
#
# Distribution (per session):
#   /api/auth/login -> /api/users/me -> one of three flows:
#     list flow   (p=0.50): /api/items?page=1..n sequential pagination,
#                           n geometric (continue p=0.60), then a detail
#                           fetch /api/items/<id> (id 1-120, 1/rank weights)
#                           with p=0.70, then /api/items/<id>/related
#                           with p=0.40.
#     write flow  (p=0.30): /api/items/<id> -> /api/items/<id>/update
#                           -> /api/users/me (verify) ; /api/notifications
#                           appended with p=0.50.
#     search flow (p=0.20): /api/search?q=<term> (8 terms, weighted)
#                           -> /api/items/<id> with p=0.75
#                           -> /api/items/<id>/related with p=0.40.
#   Any session may end with /api/auth/refresh (p=0.15). Pagination makes
#   next-key prediction easy; the flow branch after /api/users/me is the
#   hard part.
# --------------------------------------------------------------------------

_SEARCH_TERMS = ("shoes", "lamp", "desk", "chair", "phone", "watch",
                 "bag", "hat")
_SEARCH_WEIGHTS = (0.28, 0.18, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04)


def api_flow(seed: int, sessions: int) -> list[list[str]]:
    """Synthetic API-client sessions (see module notes above)."""
    _check(sessions)
    rng = random.Random(seed)
    item_weights = [1.0 / (rank + 1) for rank in range(120)]

    def item() -> int:
        return rng.choices(range(1, 121), item_weights)[0]

    out: list[list[str]] = []
    for _ in range(sessions):
        session = ["/api/auth/login", "/api/users/me"]
        roll = rng.random()
        if roll < 0.50:
            page = 1
            while True:
                session.append(f"/api/items?page={page}")
                page += 1
                if rng.random() >= 0.60 or page > 6:
                    break
            if rng.random() < 0.70:
                item_id = item()
                session.append(f"/api/items/{item_id}")
                if rng.random() < 0.40:
                    session.append(f"/api/items/{item_id}/related")
        elif roll < 0.80:
            item_id = item()
            session.append(f"/api/items/{item_id}")
            session.append(f"/api/items/{item_id}/update")
            session.append("/api/users/me")
            if rng.random() < 0.50:
                session.append("/api/notifications")
        else:
            term = rng.choices(_SEARCH_TERMS, _SEARCH_WEIGHTS)[0]
            session.append(f"/api/search?q={term}")
            if rng.random() < 0.75:
                item_id = item()
                session.append(f"/api/items/{item_id}")
                if rng.random() < 0.40:
                    session.append(f"/api/items/{item_id}/related")
        if rng.random() < 0.15:
            session.append("/api/auth/refresh")
        out.append(session)
    return out


# --------------------------------------------------------------------------
# random_walk: ADVERSARIAL. No structure to learn.
#
# Distribution (per session): length uniform 5-10; every key drawn
# independently and uniformly from /r/0 .. /r/499. Transitions carry zero
# information about the next key, so an honest predictor should score a
# hit rate near zero here and most dreams should evaporate. This workload
# exists to keep the benchmark honest: if DreamCache "wins" here, the
# accounting is broken, not the future predictable.
# --------------------------------------------------------------------------

RANDOM_POOL_SIZE = 500


def random_walk(seed: int, sessions: int) -> list[list[str]]:
    """Adversarial uniform-random sessions; prediction should fail."""
    _check(sessions)
    rng = random.Random(seed)
    out: list[list[str]] = []
    for _ in range(sessions):
        length = rng.randint(5, 10)
        out.append([f"/r/{rng.randrange(RANDOM_POOL_SIZE)}"
                    for _ in range(length)])
    return out


#: name -> generator, in benchmark display order.
WORKLOADS = {
    "shopping": shopping,
    "browsing": browsing,
    "api_flow": api_flow,
    "random_walk": random_walk,
}
