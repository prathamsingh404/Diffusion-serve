# Request lifecycle
One adapter owns the model. Scheduler owns the waiting deque. HTTP admission and polling stay on the asyncio thread. A worker thread runs a compatible batch. In direct Python use, serialize calls to a given adapter. Process-wide allocator peaks cannot isolate simultaneous launches.

The state machine in state.py begins QUEUED. Invalid inputs fail before GPU canvas construction. A budget rejection ends REJECTED. An admitted row enters INITIALIZED then DENOISING. Immutable context and residual masks are checked before COMPLETED. An unresolved site ends INCOMPLETE. Cancellation is cooperative at step boundaries. Expiry during forward takes effect on the next check. A CUDA fault can require restarting the process.

A batch shares one revision, dtype, backend, block configuration, projection, seed, trace and policy. Prefix KV is local to the batch. Completed BD3 rows stop committing after their first finished EOS block. No continuous batching. Length buckets prioritize neighbors of the oldest job. Aging caps priority advantage at one second.
