import asyncio

from orchestrator.orchestration.admission import ModelAdmission


def test_cancelled_backlog_is_reclaimed_before_release():
    async def run():
        slots = ModelAdmission(1)
        order = []

        async def call(index):
            async with slots.slot(index % 3):
                order.append(index)

        async with slots.slot():
            jobs = [asyncio.create_task(call(i)) for i in range(256)]
            await asyncio.sleep(0)
            for job in jobs[4:]:
                job.cancel()
            await asyncio.gather(*jobs[4:], return_exceptions=True)
            retained = len(slots._waiting)
        await asyncio.gather(*jobs[:4])
        assert order == [0, 3, 1, 2]
        assert retained <= 8

    asyncio.run(run())


def test_cancel_after_grant_forwards_single_slot():
    async def run():
        slots = ModelAdmission(1)
        entered = []

        async def call(index):
            async with slots.slot():
                entered.append(index)

        async with slots.slot():
            jobs = [asyncio.create_task(call(i)) for i in range(2)]
            await asyncio.sleep(0)
        jobs[0].cancel()
        await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), 2)
        assert entered == [1]
        assert slots._available == 1
        assert not slots._waiting

    asyncio.run(run())
