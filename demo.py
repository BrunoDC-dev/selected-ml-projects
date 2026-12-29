"""Run all three examples offline with CPU tensors."""

import torch

from flight import demo as flight
from propeller import demo as propeller
from sign_language import demo as signs

if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Selected ML projects | Synthetic inputs and untrained models")
    for title, example in [
        ("Propeller damage", propeller),
        ("Argentine Sign Language", signs),
        ("Rotor failure in simulation", flight),
    ]:
        print(f"\n{title}\n{'-' * len(title)}")
        example.demo()
