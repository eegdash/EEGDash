"""Check line and branch counts separately because pytest-cov combines them."""

from xml.etree import ElementTree

if __name__ == "__main__":
    report = ElementTree.parse("coverage.xml").getroot().attrib
    for metric in ("lines", "branches"):
        covered = int(report[f"{metric}-covered"])
        total = int(report[f"{metric}-valid"])
        if total <= 0:
            raise SystemExit(f"No {metric} measured")
        print(f"{metric} covered {covered}/{total} ({covered / total:.2%})")
        if 100 * covered < 90 * total:
            raise SystemExit(f"Coverage for {metric} is below 90%")
