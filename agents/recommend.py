"""Preventive actions with their reason, urgency and honesty labels. Rule-based: nothing here is executed automatically.
Cause knowledge comes from causes.json (matched on the cited log lines); generic actions come from what drove the risk.
"""
import explain as X

# per cause category: (type, action, expected effect). Effects are qualitative: nothing here has been measured.
BY_CATEGORY = {
    "hardware or application memory": [("drain node", "Stop scheduling new jobs on the affected node and run memory diagnostics", "New jobs avoid a node that may be failing")],
    "node crash": [("drain node", "Drain the node, then reboot or replace it", "Stops further jobs from failing on it")],
    "hardware": [("drain node", "Take the node out of service and run hardware diagnostics", "Avoids crashes or wrong results from faulty hardware")],
    "network": [("investigate", "Check the link and the I/O node before more compute nodes disconnect", "Catches a failing link early")],
    "network or storage": [("investigate", "Check the DataNode's disk and network; move replicas away if it keeps failing", "Reads stop depending on a weak node")],
    "storage": [("fix config", "Verify the instance disk files exist and reconcile the instance list with the hypervisor", "The periodic cache job can finish again")],
    "storage housekeeping": [("fix config", "Review image cache cleanup settings", "Less disk waste and a quieter log")],
    "capacity": [("scale out", "Add compute capacity or free resources before new VMs are refused", "New requests have somewhere to run")],
    "database": [("restart service", "Check database connections and pool size; restart the API service only if the pool is stuck", "API requests reach the database again")],
    "virtualisation": [("restart service", "Check libvirt on the host and restart the compute service if it is stuck", "VMs can be started again")],
    "application configuration": [("fix config", "Fix the job's program or directory path before resubmitting", "The job can start")],
    "security (access control)": [("investigate", "Confirm the account should have this access; correct permissions or alert security", "Closes a misconfiguration or flags misuse")],
    "security (authentication)": [("investigate", "Review failed sign-ins by source and lock the source if hostile", "Limits password guessing")],
    "state drift": [("investigate", "Compare the hypervisor's VM list with the database and clean up orphans", "Capacity figures become correct")],
}
BY_DRIVER = {
    "rising errors": ("investigate", "Look at this server now, while its errors are rising", "Time to act before users are affected"),
    "recent errors": ("investigate", "Review this server's recent errors and watch it over the next windows", "A repeat is noticed early"),
    "cpu or memory": ("scale out", "Move load off this host or add capacity before it saturates", "Keeps response times from degrading"),
    "memory growth": ("restart service", "Restart the service in a controlled way before memory runs out, then find the leak", "Avoids an unplanned out-of-memory kill"),
    "response time": ("scale out", "Add API workers or shed load, and check the database connection pool", "Requests stop queueing"),
    "error count": ("investigate", "Inspect this service's error messages and restart it if they keep climbing", "Stops the failure spreading to other services"),
}


def driver_of(features):
    text = " ".join(features)
    return "response time" if "latency" in features[0] else "cpu or memory" if features[0].startswith(("cpu", "mem")) else \
        "error count" if "errors" in text else "recent errors"


def recommend(evidence, driver="recent errors", probability=None, category=None, level="Medium", basis=None):
    """-> up to 3 actions, each with why, urgency, expected effect, confidence and what we do not know."""
    rule = None
    for e in evidence:
        r = X.rule_for(e.get("text", ""))
        if r and r["weight"] > 0 and (rule is None or r["weight"] > rule["weight"]):
            rule, line = r, e
    urgency = {"High": "now", "Medium": "today", "Low": "when convenient"}[level]
    risk = basis or ("trend rule (not validated)" if probability is None else f"model risk {probability:.0%}")
    out = []
    cat = category or (rule["category"] if rule else None)
    for kind, text, effect in BY_CATEGORY.get(cat, []):
        why = f"The recent log lines match a '{cat}' pattern: {rule['issue'].lower()}." if rule else f"The incident looks like '{cat}'."
        out.append(dict(type=kind, action=text, why=why, urgency=urgency, expected_effect=effect,
                        confidence=f"{risk}; cause from a known message pattern",
                        unknown="The root cause is not proven; confirm on the machine before acting."))
    kind, text, effect = BY_DRIVER[driver]
    out.append(dict(type=kind, action=text, why=f"The risk is driven by {driver}.", urgency=urgency, expected_effect=effect,
                    confidence=risk, unknown="No recovery time is given: we have not measured one."))
    return out[:3]
