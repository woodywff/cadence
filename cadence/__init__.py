"""Cadence: a playbook-evolving harness on top of a patched Voyager stack.

The inner loop keeps Voyager's pause behaviour and skill library, replaces the
open-ended curriculum with a selector over a fixed playbook menu, and scores
steps with program gates. The outer loop is Play -> Review -> Rewrite -> Test
-> Promote. See README.md.
"""