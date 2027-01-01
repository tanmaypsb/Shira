"""Run manually in the owner's WSL terminal. This process has no dispatch step."""

import argparse
from hashlib import sha256
import os
import signal
import sys
from time import monotonic, sleep

from agent.remediation_eligibility import MAX_AGE
from .controller import Journal, now
from .evidence import Outage, digest, require
from .investigator import Investigation
from .protocol import Approval
from .storage import Ledger, _publish, _read, _record
from .workflow import Workflow


def _wait(path, deadline):
    while monotonic() < deadline:
        try:
            path.lstat()
            return
        except FileNotFoundError:
            sleep(0.1)
    raise TimeoutError


def _pin(ledger, kind, path, record):
    # Check canonical bytes independently of the value returned by the host.
    value = sha256(_read(path)).hexdigest()
    require(value == digest(record))
    target = ledger.pins / f"{ledger.lab.session}-{kind}.sha256"
    require(not target.exists() and not target.is_symlink())
    require(not any(ledger.pins.glob(f".pending-{ledger.lab.session}-*")))
    _publish(target, (value + "\n").encode())
    ledger.pin(kind, value)
    print(f"Verified {kind} pin {target.name} {value}", flush=True)


def _timeout(*_):
    raise TimeoutError


def _approve(flow, case):
    remaining = (case.proposal.expires - now()).total_seconds()
    require(remaining > 0)
    print(f"Remaining time {remaining:.1f} seconds. Review the proposal and type the exact phrase.",
          flush=True)
    previous = signal.signal(signal.SIGALRM, _timeout)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        return flow.approve()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def run(ledger, open_flow):
    require(sys.stdin.isatty() and sys.stdout.isatty())
    session = ledger.lab.session
    report_path = ledger.root / f"investigation-{session}.json"
    with ledger.lock():
        require({p.name for p in ledger.path.iterdir()} == {"lab.json"})
        require(not ledger.claim.exists() and not ledger.claim.is_symlink())
        pins = [ledger.pins / f"{session}-{k}.sha256" for k in ("report", "approval")]
        for path in (report_path, *pins):
            require(not path.exists() and not path.is_symlink())
        seconds = min(300, (ledger.lab.expires - now()).total_seconds())
        require(seconds > 0)
        deadline = monotonic() + seconds
    print(f"READY {session} | target {ledger.lab.orders.container} | waiting up to {seconds:.0f}s",
          flush=True)
    _wait(report_path, deadline)
    flow = open_flow(session)
    require(flow.ledger.lab == ledger.lab and flow.ledger.root == ledger.root
            and flow.ledger.pins == ledger.pins)
    with ledger.lock():
        require({p.name for p in ledger.path.iterdir()} == {"lab.json", "capture.json"})
        evidence = ledger.read("capture.json", Outage)
        report = _record(report_path, Investigation)
        report.bind(evidence)
        require(evidence.lab == ledger.lab and report.provider in ("mock", "groq"))
        from agent.operational_live import verify_outage

        verify_outage(ledger, evidence, report)
        expiry = min(evidence.end + MAX_AGE, ledger.lab.expires)
        current = now()
        require(evidence.end <= current < expiry)
        _pin(ledger, "report", report_path, report)
    _wait(ledger.path / "00.json", monotonic() + (expiry - now()).total_seconds())
    with ledger.lock():
        case, approval, entries = flow._load()
        require(approval is None and entries[-1].state == "proposed"
                and case.evidence == evidence and case.investigation == report
                and case.proposal.created <= now() < expiry)
        require(not pins[1].exists() and not pins[1].is_symlink())
    issued = _approve(flow, case)
    with ledger.lock():
        actual, approval, entries = flow._load()
        require(actual == case and entries[-1].state == "approved"
                and approval == _record(ledger.path / "approval.json", Approval)
                and issued == digest(approval) and approval.issued <= now() < expiry)
        require(_record(report_path, Investigation) == report)
        _pin(ledger, "approval", ledger.path / "approval.json", approval)
        require(now() < expiry)
    print("APPROVED AND PINNED. No recovery action was requested by this terminal.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    args = parser.parse_args()
    require("GROQ_API_KEY" not in os.environ)
    journal = Journal.local(args.session)
    with journal.lock():
        require(journal.events[-1].step in ("ready", "baseline"))
        ledger = Ledger.local(args.session)
        require(journal.plan.lab(journal.ids) == ledger.lab and ledger.lab.version == "c4-isolated-lab-v3")
    run(ledger, Workflow.local)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt):
        sys.exit("Owner approval sequence stopped. Preserve the records and do not retry this session.")
