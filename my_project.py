"""CryptoBench: time key establishment, signatures and AEAD with pyca/cryptography.

Usage:  python my_project.py results/run-1
Writes raw.csv (every timed run, warm-up included) into the given directory.
"""
import csv
import os
import platform
import sys
import time

import cryptography
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import (
    ec, ed25519, mldsa, mlkem, padding, rsa, x25519,
)
from cryptography.hazmat.primitives.ciphers.aead import (
    AESGCM, AESGCMSIV, ChaCha20Poly1305,
)

RUNS = 101            # run 0 is the warm-up
RSA_KEYGEN_RUNS = 21  # RSA key generation is slow
MSG_SIZES = (64, 1024, 16384, 1048576)
SHA256 = hashes.SHA256


# ---------------------------------------------------------------- harness
def measure(w, part, alg, op, msg_bytes, fn, setup=None, runs=RUNS):
    """Time fn() `runs` times. setup() (untimed) returns the args for fn."""
    print(f"  {alg} {op} {msg_bytes if msg_bytes else ''}", flush=True)
    for run in range(runs):
        args = setup() if setup else ()
        t0 = time.perf_counter_ns()
        fn(*args)
        t1 = time.perf_counter_ns()
        w.writerow([part, alg, op, msg_bytes, run, t1 - t0])


# ------------------------------------------------------- key establishment
def bench_kem(w):
    print("Key establishment", flush=True)

    def run(name, keygen, encap, decap, keygen_runs=RUNS):
        # encap() returns (shared_secret, ciphertext); decap() uses ct below
        measure(w, "kem", name, "keygen", 0, keygen, runs=keygen_runs)
        ss, ct = encap()
        measure(w, "kem", name, "encapsulate", 0, encap)
        return ss, ct

    # RSA-OAEP
    oaep = padding.OAEP(mgf=padding.MGF1(SHA256()), algorithm=SHA256(), label=None)
    for bits in (3072, 7680):
        name = f"RSA-OAEP-{bits}"
        measure(w, "kem", name, "keygen", 0,
                lambda b=bits: rsa.generate_private_key(65537, b),
                runs=RSA_KEYGEN_RUNS)
        priv = rsa.generate_private_key(65537, bits)
        pub = priv.public_key()

        def encap(pub=pub):
            secret = os.urandom(32)
            return secret, pub.encrypt(secret, oaep)

        ss, ct = encap()
        measure(w, "kem", name, "encapsulate", 0, encap)
        assert priv.decrypt(ct, oaep) == ss
        measure(w, "kem", name, "decapsulate", 0, lambda p=priv, c=ct: p.decrypt(c, oaep))

    # ECDH
    for name, curve in (("ECDH-P-256", ec.SECP256R1()),
                        ("ECDH-P-384", ec.SECP384R1()),
                        ("ECDH-P-521", ec.SECP521R1())):
        measure(w, "kem", name, "keygen", 0, lambda c=curve: ec.generate_private_key(c))
        recv = ec.generate_private_key(curve)
        recv_pub = recv.public_key()

        def encap(curve=curve, recv_pub=recv_pub):
            eph = ec.generate_private_key(curve)
            ss = eph.exchange(ec.ECDH(), recv_pub)
            ct = eph.public_key().public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.UncompressedPoint)
            return ss, ct

        def decap(curve=curve, recv=recv, ct=None):
            pk = ec.EllipticCurvePublicKey.from_encoded_point(curve, ct)
            return recv.exchange(ec.ECDH(), pk)

        ss, ct = encap()
        assert decap(ct=ct) == ss
        measure(w, "kem", name, "encapsulate", 0, encap)
        measure(w, "kem", name, "decapsulate", 0, lambda d=decap, c=ct: d(ct=c))

    # X25519
    name = "X25519"
    measure(w, "kem", name, "keygen", 0, x25519.X25519PrivateKey.generate)
    recv = x25519.X25519PrivateKey.generate()
    recv_pub = recv.public_key()

    def encap_x():
        eph = x25519.X25519PrivateKey.generate()
        ss = eph.exchange(recv_pub)
        ct = eph.public_key().public_bytes_raw()
        return ss, ct

    def decap_x(ct):
        return recv.exchange(x25519.X25519PublicKey.from_public_bytes(ct))

    ss, ct = encap_x()
    assert decap_x(ct) == ss
    measure(w, "kem", name, "encapsulate", 0, encap_x)
    measure(w, "kem", name, "decapsulate", 0, lambda: decap_x(ct))

    # ML-KEM
    for name, cls in (("ML-KEM-768", mlkem.MLKEM768PrivateKey),
                      ("ML-KEM-1024", mlkem.MLKEM1024PrivateKey)):
        measure(w, "kem", name, "keygen", 0, cls.generate)
        priv = cls.generate()
        pub = priv.public_key()
        a, b = pub.encapsulate()
        # shared secret is 32 bytes; the ciphertext is much longer
        ss, ct = (a, b) if len(a) == 32 else (b, a)
        assert len(ss) == 32 and priv.decapsulate(ct) == ss
        measure(w, "kem", name, "encapsulate", 0, pub.encapsulate)
        measure(w, "kem", name, "decapsulate", 0, lambda p=priv, c=ct: p.decapsulate(c))


# -------------------------------------------------------------- signatures
def bench_signatures(w):
    print("Digital signatures", flush=True)
    msg = os.urandom(1024)

    def run(name, keygen, sign, verify, keygen_runs=RUNS):
        measure(w, "signature", name, "keygen", 0, keygen, runs=keygen_runs)
        priv = keygen()
        pub = priv.public_key()
        measure(w, "signature", name, "sign", 0, lambda: sign(priv, msg))
        sig = sign(priv, msg)
        verify(pub, sig, msg)  # raises if the signature is invalid
        measure(w, "signature", name, "verify", 0, lambda: verify(pub, sig, msg))

    # RSA-PSS
    pss = padding.PSS(mgf=padding.MGF1(SHA256()), salt_length=SHA256().digest_size)
    for bits in (3072, 7680):
        run(f"RSA-PSS-{bits}",
            lambda b=bits: rsa.generate_private_key(65537, b),
            lambda k, m: k.sign(m, pss, SHA256()),
            lambda p, s, m: p.verify(s, m, pss, SHA256()),
            keygen_runs=RSA_KEYGEN_RUNS)

    # ECDSA
    for name, curve, h in (("ECDSA-P-256", ec.SECP256R1(), hashes.SHA256),
                           ("ECDSA-P-384", ec.SECP384R1(), hashes.SHA384),
                           ("ECDSA-P-521", ec.SECP521R1(), hashes.SHA512)):
        alg = ec.ECDSA(h())
        run(name,
            lambda c=curve: ec.generate_private_key(c),
            lambda k, m, a=alg: k.sign(m, a),
            lambda p, s, m, a=alg: p.verify(s, m, a))

    # Ed25519
    run("Ed25519",
        ed25519.Ed25519PrivateKey.generate,
        lambda k, m: k.sign(m),
        lambda p, s, m: p.verify(s, m))

    # ML-DSA
    for name, cls in (("ML-DSA-44", mldsa.MLDSA44PrivateKey),
                      ("ML-DSA-65", mldsa.MLDSA65PrivateKey),
                      ("ML-DSA-87", mldsa.MLDSA87PrivateKey)):
        run(name, cls.generate,
            lambda k, m: k.sign(m),
            lambda p, s, m: p.verify(s, m))


# ------------------------------------------------- authenticated encryption
def bench_aead(w):
    print("Authenticated encryption", flush=True)
    for name, cls, key_len in (("AES-128-GCM", AESGCM, 16),
                               ("AES-256-GCM", AESGCM, 32),
                               ("ChaCha20-Poly1305", ChaCha20Poly1305, 32),
                               ("AES-256-GCM-SIV", AESGCMSIV, 32)):
        for n in MSG_SIZES:
            aead = cls(os.urandom(key_len))
            msg = os.urandom(n)
            measure(w, "aead", name, "encrypt", n,
                    lambda nonce, a=aead, m=msg: a.encrypt(nonce, m, None),
                    setup=lambda: (os.urandom(12),))
            nonce = os.urandom(12)
            ct = aead.encrypt(nonce, msg, None)
            assert aead.decrypt(nonce, ct, None) == msg
            measure(w, "aead", name, "decrypt", n,
                    lambda a=aead, nc=nonce, c=ct: a.decrypt(nc, c, None))


# -------------------------------------------------------------------- main
def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python my_project.py <output-directory>")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    print("Python", sys.version.split()[0], "|", platform.platform(), "|",
          platform.processor(), "| cores:", os.cpu_count())
    print("cryptography", cryptography.__version__)
    try:
        from cryptography.hazmat.backends.openssl.backend import backend
        print("OpenSSL", backend.openssl_version_text())
    except Exception:
        print("OpenSSL: could not read version from cryptography")

    with open(os.path.join(out_dir, "raw.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "algorithm", "operation", "message_bytes", "run", "nanoseconds"])
        bench_kem(w)
        bench_signatures(w)
        bench_aead(w)
    print("Done.")


if __name__ == "__main__":
    main()
