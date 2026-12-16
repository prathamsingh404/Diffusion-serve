from diffusionserve.models import Adapter
from diffusionserve.scheduler import Scheduler
from diffusionserve.state import Options, Request

scheduler = Scheduler(Adapter(), size=2)
for prompt in ["Return the number five.", "Return the number seven."]:
    scheduler.add(Request(prompt, Options(16, 8)))
while scheduler.queue:
    batch = scheduler.take()
    scheduler.run(batch)
    for r in batch:
        print(r.id, r.status, r.text)
