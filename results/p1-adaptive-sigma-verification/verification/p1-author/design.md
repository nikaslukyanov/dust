P1 keeps Recipe and accounting unchanged. A validated immutable SigmaConfig describes a fixed vector or bounded EMA policy. DUST owns a SigmaController only in EMA mode. It stages one transition from uncentered valid-target counts and commits it after optimizer.step or during explicit frozen history. The transition contains the used vector, prior EMA, exact counts, new EMA, and next vector. Checkpoint state carries the canonical sigma configuration and committed transition with the model, optimizer, and RNG. Fixed sigma uses the same estimator math and pays no signal cost.

Putting this state in Recipe would mix mutable policy state with immutable allocation/accounting settings and spread checkpoint duties. The explicit controller is the smaller boundary.

Feature work
1. Trace the affected subsystem.
2. Architect for the shape.
3. Throughput checkpoint.
   - Blocking first steps. Verify P0 head, confirm data shape, run focused red tests.
   - Independent workstreams. P0 and scientific protocol are owned by the parent. P1 changes share the same controller interface.
   - Shared mutable state. Exclusive code worktree and evidence directory; DUST owns controller state.
   - Smallest safe decomposition. One code owner; estimator/checkpoint, diagnostics, and campaign delivered in order.
4. Implement directly under the Feature playbook worker exception. No nested workers.
5. Verify the actual public toy surface.
6. Commit small verified units.
7. Independent review is parent-owned.
8. Skip opening PR. The parent owns publication.
