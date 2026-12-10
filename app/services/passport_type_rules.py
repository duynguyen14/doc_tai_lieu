"""Configurable document-code rules. Issuer is never inferred from nationality."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path


class PassportTypeRules:
    def __init__(self, path: Path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.version = payload["version"]
        self.rules = payload["rules"]
        ids = set()
        for rule in self.rules:
            if rule["id"] in ids or rule.get("canonical") not in {None, "1", "2", "3"}:
                raise ValueError("Invalid or duplicate passport type rule")
            ids.add(rule["id"])
            if not re.fullmatch(r"P[A-Z<]?", rule["document_code"]):
                raise ValueError("Invalid passport document code")
            if rule.get("issuer", "*") != "*" and not re.fullmatch(r"[A-Z]{3}", rule["issuer"]):
                raise ValueError("Passport rule issuer must be an MRZ country code")
            for key in ("issued_before", "issued_from"):
                if rule.get(key):
                    date.fromisoformat(rule[key])

    def resolve(self, raw, *, issuing_country=None, issue_date=None):
        code = re.sub(r"\s+", "", str(raw or "")).upper()
        issuer = str(issuing_country or "").strip().upper()
        if issuer and not re.fullmatch(r"[A-Z]{3}", issuer):
            return {
                "status": "UNMAPPED",
                "canonical": None,
                "candidates": [],
                "rule_ids": ["INVALID_ISSUER"],
            }
        # A full MRZ prefix carries its own issuer, independent of the holder's citizenship.
        if (len(code) == 5 or "<" in code[5:]) and re.match(r"^P[A-Z<][A-Z]{3}", code):
            embedded = code[2:5]
            if issuer and issuer != embedded:
                return {
                    "status": "UNMAPPED",
                    "canonical": None,
                    "candidates": [],
                    "rule_ids": ["CONFLICTING_ISSUER"],
                }
            issuer, code = embedded, code[:2]
        if not re.fullmatch(r"P[A-Z<]?", code):
            return None
        issued = None
        if issue_date:
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
                try:
                    issued = datetime.strptime(str(issue_date), fmt).date().isoformat()
                    break
                except ValueError:
                    continue
        applicable = [
            rule
            for rule in self.rules
            if rule["document_code"] == code
            and (not issuer or rule.get("issuer", "*") == "*" or rule["issuer"] == issuer)
        ]
        if issuer and any(rule.get("issuer", "*") == issuer for rule in applicable):
            applicable = [rule for rule in applicable if rule.get("issuer", "*") == issuer]
        possible = []
        for rule in applicable:
            if issued and (
                (rule.get("issued_before") and issued >= rule["issued_before"])
                or (rule.get("issued_from") and issued < rule["issued_from"])
            ):
                continue
            possible.append(rule)
        codes = sorted({rule["canonical"] for rule in possible if rule["canonical"] is not None})
        unknown = any(rule["canonical"] is None for rule in possible) or (
            not issuer and any(rule.get("issuer", "*") != "*" for rule in possible)
        )
        status = "RULE" if len(codes) == 1 and not unknown else "AMBIGUOUS" if codes else "UNMAPPED"
        return {
            "status": status,
            "canonical": codes[0] if status == "RULE" else None,
            "candidates": codes if status == "AMBIGUOUS" else [],
            "rule_ids": [rule["id"] for rule in possible]
            + (["INVALID_ISSUE_DATE"] if issue_date and not issued else []),
        }
