from __future__ import annotations
import torch
import asyncio
from dataclasses import dataclass

@dataclass
class InferenceJob:
    request_id: str
    input_tensor: torch.Tensor
    created_ts: float
    future: asyncio.Future
    input_kind: str

@dataclass
class BatchResult:
    request_id: str
    output: torch.Tensor
    queue_wait_ms: float
    inference_ms: float
    batch_size: int

class MicroBatcher:
    def __init__ (self, model, device, dtype, max_batch_size, max_wait_ms, name):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.max_batch_size = int(max_batch_size)
        self.max_wait_ms = int(max_wait_ms)
        self.name = name

        # Internal State
        self.queue: asyncio.Queue[InferenceJob] = asyncio.Queue()
        self._stop_event = asyncio.Event()
        self._batch_seq = 0

    
    async def submit(self, request_id, x):
        loop = asyncio.get_running_loop()
        fut = loop.create_future()

        enqueue_ts = loop.time()

        job = InferenceJob(request_id, x, enqueue_ts, fut, self.name)

        await self.queue.put(job)

        result = await fut
        return result

    
    async def _collect_batch(self):
        batch = []
        first_job = await self.queue.get()
        batch.append(first_job)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + (self.max_wait_ms / 1000.0)

        while len(batch) < self.max_batch_size:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                job = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                batch.append(job)
            except asyncio.TimeoutError:
                break
        return batch


    def _run_batch(self, jobs):
        if len(jobs) == 0:
            return []
        kind = jobs[0].input_kind
        
        if kind == "cnn":
            imgs = [job.input_tensor for job in jobs]
            X = torch.stack(imgs, dim=0)
            
        elif kind == "mlp":
            xs = [job.input_tensor for job in jobs]
            X = torch.stack(xs, dim=0)

        else:
            raise ValueError(f"Unknown input_kind: {kind}")
        
        X = X.to(device=self.device, dtype=self.dtype)

        with torch.no_grad():
            Y = self.model(X)

        rows = Y.unbind(dim=0) 
        return list(rows)


    async def worker_loop(self):

        loop = asyncio.get_running_loop()

        while not self._stop_event.is_set():
            jobs = await self._collect_batch()

            if not jobs:
                continue

            batch_start = loop.time()

            try:
                
                results = self._run_batch(jobs)

                inference_ms = (loop.time() - batch_start) * 1000

                for job, result in zip(jobs, results):

                    queue_wait_ms = (batch_start - job.created_ts) * 1000

                    if not job.future.done():
                        job.future.set_result(BatchResult(
                            job.request_id,
                            result,
                            queue_wait_ms,
                            inference_ms,
                            len(jobs),
                        ))
            
            except Exception as e:
                for job in jobs:
                    if not job.future.done():
                        job.future.set_exception(e)
