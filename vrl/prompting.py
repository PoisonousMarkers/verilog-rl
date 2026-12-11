SYSTEM = ("You are an expert digital hardware engineer. Write synthesizable SystemVerilog-2012 "
          "that is correct first and uses as little logic as possible.")

INSTRUCTION = ("\n\nRespond with the complete implementation of module TopModule in a single "
               "```verilog code block. Do not include a testbench.")


def chat_messages(spec: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": spec.strip() + INSTRUCTION}]
