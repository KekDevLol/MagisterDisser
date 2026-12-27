async def uppercase(inputs: tuple[str, ...]) -> str:
    return " ".join(inputs).upper()


async def length(inputs: tuple[str, ...]) -> str:
    return str(sum(map(len, inputs)))
