from .anchor_boundary_baseline import features


def test_lexical_features_keep_neighbours_but_never_identify_the_number():
    a=["பணம்","₹0012.50", "இன்று","due"]
    b=["பணம்","₹832.07", "இன்று","due"]
    assert features(a,"ta-en",1,True)==features(b,"ta-en",1,True)
    assert features(a,"ta-en",1,True)!=features(a[:2]+["நாளை","due"],"ta-en",1,True)
    assert all("word=" not in k for k in features(a,"ta-en",1,False))
