"""MI300X at 15.7 GiB. Yildirim et al., SpecSearch, Tables III, XIV, XVI.

https://arxiv.org/abs/2611.22296v1 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
Transcribed, joined and scaled to units of 0.01 thousand tokens/s.
"""

from typing import NamedTuple

# Output cap, concurrency, AR pair, default SD pair, k=3,7,15 pairs, IDW, Jev.
# Each pair is fp16 then fp8 KV; choices index AR and the three static SD pairs.
_TABLE = """
256 8 188 190 426 455 349 375 432 463 426 455 5 6
256 32 515 575 718 814 815 890 835 912 718 814 5 3
256 64 821 934 845 893 1069 1130 1009 1128 845 893 5 3
256 128 1198 1391 938 1013 1315 1421 1235 1253 938 1013 3 3
1024 8 181 186 358 418 294 347 368 431 358 418 5 6
1024 32 392 484 609 689 701 815 703 813 609 689 5 3
1024 64 585 716 721 853 846 965 855 989 721 853 5 3
1024 128 832 1076 814 1013 954 1192 936 1075 814 1013 3 3
2048 8 175 181 342 403 264 319 338 401 342 403 5 7
2048 32 314 393 550 647 580 670 639 679 550 647 5 5
2048 64 462 573 639 748 688 820 686 776 639 748 5 3
2048 128 605 879 690 891 762 904 771 858 690 891 3 3
"""


class Workload(NamedTuple):
    cap: int
    concurrency: int
    rates: tuple[int, ...]
    idw: int
    jev: int


def workloads() -> list[Workload]:
    result = []
    for line in _TABLE.strip().splitlines():
        cap, batch, ar16, ar8, default16, default8, *sd, idw, jev = map(
            int, line.split()
        )
        if len(sd) != 6 or sd[-2:] != [default16, default8]:
            raise ValueError("Inconsistent default SD or missing static policy")
        rates = (ar16, ar8, *sd)
        if min(rates) <= 0 or not (0 <= idw < 8 and 0 <= jev < 8):
            raise ValueError("Invalid throughput or action index")
        result.append(Workload(cap, batch, rates, idw, jev))
    expected = {(cap, b) for cap in (256, 1024, 2048) for b in (8, 32, 64, 128)}
    if (
        len(result) != len(expected)
        or {(r.cap, r.concurrency) for r in result} != expected
    ):
        raise ValueError("Missing or duplicated MI300X workload")
    return result
