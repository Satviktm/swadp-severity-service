from lambda_function import decide

def test_attacked_plant():
    out = decide({"ransomware": 900, "dos": 60, "normal": 40}, n_classes=15, tau=0.6)
    assert out["add_noise"] is True and abs(out["severity"] - 0.8551) < 1e-4

def test_even_mix():
    out = decide({f"a{i}": 100 for i in range(15)}, n_classes=15, tau=0.7)
    assert out["add_noise"] is False and out["severity"] == 0.0

if __name__ == "__main__":
    test_attacked_plant(); test_even_mix(); print("both tests passed")