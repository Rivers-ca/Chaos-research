"""Add a dependency-light confirmation summary, uncertainty, and loading guide."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import random
import re
import statistics


def summarize(study: Path):
    results = json.loads((study / "experiment_results.json").read_text())
    selected = results["selected"]
    if selected is None:
        print("No candidate passed the prespecified occupancy checks.")
        return None
    records = json.loads((study / "confirmation_per_ic.json").read_text())
    if len(records) != 100:
        raise ValueError("expected 100 confirmation ICs")
    pairs = []
    for index in range(0, len(records), 2):
        left, right = records[index:index + 2]
        a, b = left["initial_state"], right["initial_state"]
        if a != [-b[0], -b[1], b[2]]:
            raise ValueError("confirmation ICs are not the documented mirror pairs")
        pairs.append((left["negative_fraction"] + right["negative_fraction"]) / 2)
    mean = statistics.mean(pairs)
    if not math.isclose(mean, selected["confirmation"]["mean_fraction"], abs_tol=1e-12):
        raise ValueError("per-IC measurements disagree with confirmation summary")
    rng = random.Random(20261115)
    means = sorted(statistics.mean(rng.choices(pairs, k=len(pairs))) for _ in range(5000))
    def percentile(fraction):
        location = fraction * (len(means) - 1)
        low = math.floor(location)
        return means[low] + (location - low) * (means[math.ceil(location)] - means[low])
    interval = [percentile(.025), percentile(.975)]
    confirmed = selected["confirmation"]
    prior = selected["prior_controller_confirmation"]
    reduction = 1 - confirmed["mean_absolute_forcing"] / prior["mean_absolute_forcing"]
    selected["descriptive_pair_bootstrap_95_interval"] = interval
    selected["mean_forcing_reduction_vs_matched_prior"] = reduction
    selected["deployment_api"] = "MinimizeDQNLookahead.load_selected_controller(study).select_forcing(state)"
    (study / "selected_policy.json").write_text(json.dumps(selected, indent=2))
    rows = ["| Policy on the same 100 confirmation ICs | Occupancy | Mean absolute forcing | RMS forcing | ICs >50% |",
            "|---|---|---|---|---|"]
    for label, value in (
        ("Zero forcing", selected["zero_forcing_confirmation"]),
        ("Previous long-discount DQN", prior),
        ("New DQN, full output", selected["unattenuated_confirmation"]),
        ("Selected attenuated DQN", confirmed),
    ):
        rows.append(f"| {label} | {value['mean_fraction']:.4%} | {value['mean_absolute_forcing']:.6f} | {value['rms_forcing']:.6f} | {value['ics_above_50_percent']}/100 |")
    caution = ("The interval includes 50%. The point-mean constraint passed, but a reliable margin above 50% is not established; treat the controller as provisional."
               if interval[0] <= .5 else
               "This descriptive interval stays above 50%, but it does not establish performance across training seeds or other IC distributions.")
    selected["validation_status"] = "provisional_margin" if interval[0] <= .5 else "descriptive_margin_above_threshold"
    (study / "selected_policy.json").write_text(json.dumps(selected, indent=2))
    addition = ("\n## Matched confirmation and uncertainty\n\n" + "\n".join(rows) + "\n\n"
                f"Mean absolute forcing fell by {reduction:.2%} relative to the previous controller on these exact ICs. "
                f"The selected point mean is {mean:.4%}; descriptive pair-bootstrap 95% interval [{interval[0]:.4%}, {interval[1]:.4%}]. "
                "The bootstrap resamples the 50 mirrored IC pairs, not 100 independent ICs. It is a post-selection descriptive interval, not a formal guarantee after repeated acceptance checks. " + caution + "\n\n"
                "## Applying the selected gain\n\nThe reported forcing requires the saved output gain. Loading the unattenuated network alone will not reproduce it.\n\n"
                "```python\nimport sys\nfrom pathlib import Path\nsys.path.insert(0, 'Q-Learning')\nfrom MinimizeDQNLookahead import load_selected_controller\n\n"
                f"controller = load_selected_controller(Path({str(study)!r}))\n"
                "u = controller.select_forcing(state)  # actual forcing, one current-state network pass\n```\n\n"
                "The controller's `settings` contain the scaled action range if it is used with the existing discrete environment. No rollout, planning search, or future observation is used to choose an action.\n")
    report = study / "REPORT.md"
    text = report.read_text().split("\n## Matched confirmation and uncertainty", 1)[0]
    text = re.sub(r"\n> Validation status:.*?\n", "\n", text)
    heading, rest = text.split("\n", 1)
    text = heading + "\n\n> Validation status: " + caution + "\n" + rest
    report.write_text(text + addition)
    page = study / "index.html"
    original = page.read_text().split("<!-- confirmation-summary -->", 1)[0].replace("</html>", "")
    original = re.sub(r"<!-- threshold-status -->.*?<!-- /threshold-status -->", "", original, flags=re.S)
    banner = '<!-- threshold-status --><p style="padding:16px;background:#fff4d6;border-left:4px solid #a76b00"><strong>Validation status:</strong> ' + html.escape(caution) + '</p><!-- /threshold-status -->'
    original = original.replace("</h1>", "</h1>" + banner, 1)
    table = "<table><tr>" + "".join(f"<th>{html.escape(value.strip())}</th>" for value in rows[0].strip("|").split("|")) + "</tr>"
    for row in rows[2:]:
        table += "<tr>" + "".join(f"<td>{html.escape(value.strip())}</td>" for value in row.strip("|").split("|")) + "</tr>"
    table += "</table>"
    page.write_text(original + "<!-- confirmation-summary --><h2>Matched confirmation</h2>" + table +
                    f"<p>{html.escape(caution)}</p><p>Descriptive 95% interval: {interval[0]:.4%}–{interval[1]:.4%}.</p></html>")
    print(json.dumps({"gamma": selected["gamma"], "gain": selected["gain"], "occupancy": mean,
                      "mean_absolute_forcing": confirmed["mean_absolute_forcing"], "interval": interval,
                      "forcing_reduction": reduction}, indent=2))
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    summarize(parser.parse_args().study)
