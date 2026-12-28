#!/usr/bin/env python3
"""Generate golden test vectors for ygg-genkeys-gpu-cpp.

Sources of truth:
  * hashlib (SHA-512)
  * PyNaCl (Ed25519 seed -> public key)
  * Pure-python reimplementation of yggdrasil-go src/address/address.go
    (AddrForKey / SubnetForKey) -- cross-checked against the vectors from
    yggdrasil-cpp-genkeys tests and yggdrasil-go address_test.go
  * Pure-python edwards25519 point arithmetic for curve constants and
    small multiple-of-B spot checks.

Output: tests/vectors_gen.hpp (C++ data) + a verification summary on stdout.
"""
import hashlib
import secrets
import struct

from nacl.signing import SigningKey

P = 2**255 - 19
D = (-121665 * pow(121666, -1, P)) % P
I = pow(2, (P - 1) // 4, P)   # sqrt(-1) mod p
BY = (4 * pow(5, -1, P)) % P   # base point y = 4/5

# ---------------------------------------------------------------- edwards25519
def add(Pt, Qt):
    """Affine twisted-edwards addition, a = -1."""
    (x1, y1), (x2, y2) = Pt, Qt
    dxdy = (D * x1 * x2 * y1 * y2) % P
    x3 = (x1 * y2 + y1 * x2) * pow(1 + dxdy, -1, P)
    y3 = (y1 * y2 + x1 * x2) * pow(1 - dxdy, -1, P)
    return (x3 % P, y3 % P)

BASE = (None, BY)  # x recovered below

def recover_x(y, sign):
    """x from curve: -x^2+y^2 = 1+d x^2 y^2  =>  x^2 = (y^2-1)/(d y^2+1)."""
    yy = (y * y) % P
    num = (yy - 1) % P
    den = (D * yy + 1) % P
    xx = num * pow(den, -1, P) % P
    root = pow(xx, (P + 3) // 8, P)          # candidate sqrt
    if (root * root - xx) % P != 0:
        root = root * I % P
    assert (root * root - xx) % P == 0
    if root & 1 != sign:
        root = P - root
    assert 0 <= root < P and root & 1 == sign
    return root

BX = recover_x(BY, 0)
BASE = (BX, BY)

def scalarmult(n, Pt=BASE):
    n &= (1 << 255) - 1
    R, A = None, Pt
    while n:
        if n & 1:
            R = A if R is None else add(R, A)
        A = add(A, A)
        n >>= 1
    return R

def encode_point(Pt):
    x, y = Pt
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")

def clamp(h32):
    a = bytearray(h32)
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return int.from_bytes(a, "little")

def ed25519_pub(seed: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    s = clamp(h[:32])
    return encode_point(scalarmult(s))

# --------------------------------------------------------- yggdrasil address
def addr_for_key(pub: bytes):
    """Port of yggdrasil-go address.AddrForKey."""
    buf = bytes(b ^ 0xFF for b in pub)          # invert
    done = False
    ones = 0
    bits = 0
    nbits = 0
    temp = bytearray()
    for idx in range(8 * len(buf)):
        bit = (buf[idx // 8] & (0x80 >> (idx % 8))) >> (7 - (idx % 8))
        if not done and bit != 0:
            ones += 1
            continue
        if not done and bit == 0:
            done = True
            continue
        bits = (bits << 1) | bit
        nbits += 1
        if nbits == 8:
            nbits = 0
            temp.append(bits)
            bits = 0  # Go 'byte' implicitly truncates; mirror that here
    return bytes([0x02, ones]) + bytes(temp[:14])

def subnet_for_key(pub: bytes):
    a = addr_for_key(pub)
    return bytes([a[0] | 0x01]) + a[1:8]  # Subnet is 8 bytes: prefix|1 + addr[1..7]

def leading_zero_bits(pub: bytes):
    n = 0
    for b in pub:
        if b == 0:
            n += 8
        else:
            n += 8 - b.bit_length()
            break
    return n

# ------------------------------------------------------------------ vectors
USER_VECTORS = [
    # (secret_hex(96), public_hex(64), ipv6) from yggdrasil-cpp-genkeys tests
    ("ef04f3926ed9959d407ab2c14c04fe4742cdf833bad31ea8c797b6ee10e7a5e2c14f47307e7b1a45df5ba772fe1f36249996df3cd346e192f0e9eff49fa4c506",
     "c14f47307e7b1a45df5ba772fe1f36249996df3cd346e192f0e9eff49fa4c506",
     "200:7d61:719f:309:cb74:4148:b11a:3c1"),
    ("9637c64de3d10267da878639fb1a0fdf4780e9a0c0ccdb09d00bfe1a826957dd22e5d58fd303e03f53afaea60bfc3aa7399451a7f93a4b0cb64cebb37486a5f4",
     "22e5d58fd303e03f53afaea60bfc3aa7399451a7f93a4b0cb64cebb37486a5f4",
     "202:e8d1:5381:67e0:fe05:6282:8acf:a01e"),
    ("0ed9606e036b5f98c5dc75ea1515ce7fd4e8334d1410ab0277f20ff1f440ec100abe528a543de22692585544283aaaa12fb8986b6b8ce1c79621806c595d234d",
     "0abe528a543de22692585544283aaaa12fb8986b6b8ce1c79621806c595d234d",
     "204:a835:aeb5:7843:bb2d:b4f5:577a:f8aa"),
    ("f668b7b652c128957630ed2cfb1ab49d1eddc69f300f3a779e7da6f5ea6c02040797da333a28364fa0bb2628e729ccbca5cfb56e67d50ea1b5d525a5d127ebbb",
     "0797da333a28364fa0bb2628e729ccbca5cfb56e67d50ea1b5d525a5d127ebbb",
     "205:1a09:7331:75f2:6c17:d136:75c6:358c"),
    ("cd78726c405ab81d1bf57e79ea30b19b608a4728c9d2d71e31bb8ca0ce49da4404b75fe32ffcb55577968c8f42c30b371d06dd90a4e536a9ebd5fec15b31d650",
     "04b75fe32ffcb55577968c8f42c30b371d06dd90a4e536a9ebd5fec15b31d650",
     "205:d228:734:d2:aaa2:1a5c:dc2f:4f3d"),
    ("67d7724bde90c131ddead5bb742934ca03b9932b4a05fd1e0229a9686b7c19d30119c59c457c25c89e0f83401bc85b45753fcf1e0d23d671df908dd7846da6d9",
     "0119c59c457c25c89e0f83401bc85b45753fcf1e0d23d671df908dd7846da6d9",
     "207:e63a:63ba:83da:3761:f07c:bfe4:37a4"),
    ("3243d7a38b7e187abdbc9322388a699d111cf82b265e1bb9e6e50acdeb1b90270045e6aa0bdc20de7f36db2b9b1cae54acb12a2044bd8885523a1106dcb012c7",
     "0045e6aa0bdc20de7f36db2b9b1cae54acb12a2044bd8885523a1106dcb012c7",
     "209:e865:57d0:8f7c:8603:2493:5193:8d46"),
    ("bf65b40a891e0143f28068be7fd049f985e1ee6289927d1b00e2df8790e8a80a0032d82134ffb57b33bc2e895f3e47ef58004f46b36ea85cf7b8d44a27f0d2b8",
     "0032d82134ffb57b33bc2e895f3e47ef58004f46b36ea85cf7b8d44a27f0d2b8",
     "20a:693e:f658:254:2662:1e8b:b506:dc0"),
    ("daab84b6aeff19ae3699fb1849d7db7043832d2dce5a3a4052f2e80c30c93a6e00250400e57091276c19ec59d63b142ecb40777f17f6d991f470a4e4b80cd2f4",
     "00250400e57091276c19ec59d63b142ecb40777f17f6d991f470a4e4b80cd2f4",
     "20a:d7df:f8d4:7b76:c49f:309d:314e:275e"),
    ("68857c1e98b8efbad8d59016f92c1ddabadccd39bdf79a7f75bd6fe971a961c700018cc016d1209a76cce26cc9dabcdbb0b1804cc2d5760658e92c936a05714f",
     "00018cc016d1209a76cce26cc9dabcdbb0b1804cc2d5760658e92c936a05714f",
     "20f:733f:e92e:df65:8933:1d93:3625:4324"),
    ("c2bc125f6dadb694d0d75ccfdd45a3b47f09a1e766541686d029671ed5e675e80000f9544d6c8a7af736099520a047d475008a4a503fc9b7447fc55bc3a0784f",
     "0000f9544d6c8a7af736099520a047d475008a4a503fc9b7447fc55bc3a0784f",
     "210:d57:6526:eb0a:1193:ecd5:bebf:7057"),
    ("cd284fe4acb7f3c3408041dc490a02d4b0f00bf9ecedd4e31dff2a9ec6e764d50000ef1128c608749751063ce4076fb7c24acb9b26957f1b19c6ed002dd7c012",
     "0000ef1128c608749751063ce4076fb7c24acb9b26957f1b19c6ed002dd7c012",
     "210:21dd:ae73:ef16:d15d:f386:37f1:2090"),
    ("f7860422730fc5da3903f9d808ec19fe17057ad40bcc702c3e85b784622b712e000081405784799cace422014817a8e21109774eded99266d83851b08ca40b4d",
     "000081405784799cace422014817a8e21109774eded99266d83851b08ca40b4d",
     "210:fd7f:50f7:cc6:a637:bbfd:6fd0:ae3b"),
    ("ce6af9a4d25ef85e69ad3e4385ab599ded9eebcb2e3e78fb6667c2c8f66584fa000046c525cf837e4fd0686c01a83907723283e90a4076c740088a827e8cee05",
     "000046c525cf837e4fd0686c01a83907723283e90a4076c740088a827e8cee05",
     "211:e4eb:68c1:f206:c0be:5e4f:f95f:1be2"),
    ("cf60fb9ead5af816e3ee03fa0f4c246c2d1e4ad1ed0d248174a4076e3f2d686d000029feef95abcd6bb9175dacf02029fd859aee0296b3fed10dc05034a5b32a",
     "000029feef95abcd6bb9175dacf02029fd859aee0296b3fed10dc05034a5b32a",
     "212:b008:8352:a194:a237:4512:987e:feb0"),
    ("b96c9de947c031e3116bc99cb0f9fae9e0bbf5787c23eef3901541132b9cf6da000018c0e3588a5b31b91786fbb8484306e37a9ddec05fe0a11facc5d5f75c95",
     "000018c0e3588a5b31b91786fbb8484306e37a9ddec05fe0a11facc5d5f75c95",
     "213:73f1:ca77:5a4c:e46e:8790:447b:7bcf"),
    ("a2c41919e4b7bdc15f2da66941a6c013f60d6685e97d30bf2724c18e6e1d849c000005a10b587db1d8ce75cf8d8f4988362069ec411f751a6a15f5b030911ea6",
     "000005a10b587db1d8ce75cf8d8f4988362069ec411f751a6a15f5b030911ea6",
     "215:97bd:29e0:9389:cc62:8c1c:9c2d:9df2"),
]

# yggdrasil-go src/address/address_test.go
GO_TEST_PUB = bytes([189, 186, 207, 216, 34, 64, 222, 61, 205, 18, 57, 36, 203, 181, 82, 86,
                     251, 141, 171, 8, 170, 152, 227, 5, 82, 138, 184, 79, 65, 158, 110, 251])
GO_TEST_ADDR = bytes([2, 0, 132, 138, 96, 79, 187, 126, 67, 132, 101, 219, 141, 182, 104, 149])
GO_TEST_SUBNET = bytes([3, 0, 132, 138, 96, 79, 187, 126])

# Original ed25519 test vectors (ed25519.cr.yp.to/python/sign.input lines 1-3,
# identical to RFC 8032 section 7.1 TEST 1-3 seed/public pairs):
RFC8032 = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"),
]

def main():
    rng = secrets.SystemRandom()
    out = []
    report = []

    def check(cond, msg):
        if not cond:
            raise SystemExit("VERIFICATION FAILED: " + msg)
        report.append("ok  " + msg)

    # ---- 1. verify user vectors with pynacl + our address port ---------
    for sec, pub, ip in USER_VECTORS:
        seed = bytes.fromhex(sec)[:32]
        pk = SigningKey(seed).verify_key.encode()
        check(pk.hex() == pub, f"pynacl reproduces old-repo pub {pub[:16]}...")
        check(encode_point(scalarmult(clamp(hashlib.sha512(seed).digest()[:32]))) == pk,
              f"pure-python ed25519 reproduces pub {pub[:16]}...")
        a = addr_for_key(pk)
        check(a.hex() == subnet_check_helper(ip, pk), f"address matches {ip}")
    # compare ipv6 textual form using ipaddress
    import ipaddress
    for sec, pub, ip in USER_VECTORS:
        pk = bytes.fromhex(pub)
        a = ipaddress.IPv6Address(addr_for_key(pk))
        check(a.compressed == ip, f"IPv6 text {ip} == {a.compressed}")

    check(addr_for_key(GO_TEST_PUB) == GO_TEST_ADDR, "go address_test AddrForKey")
    check(subnet_for_key(GO_TEST_PUB) == GO_TEST_SUBNET, "go address_test SubnetForKey")

    # ---- 2. curve constants spot checks --------------------------------
    check((I * I) % P == P - 1, "I^2 == -1")
    check((D * 121666 + 121665) % P == 0, "d == -121665/121666")
    x, y = BASE
    check((-x * x + y * y) % P == (1 + D * x * x * y * y) % P, "B on curve")
    check(BY == (4 * pow(5, -1, P)) % P, "By == 4/5")

    # ---- 3. small multiples of B (spot checks for comb tables) ---------
    small = {}
    for n in [1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 255, 256, 1023, 1024, 4096]:
        small[n] = encode_point(scalarmult(n))
    # cross-check with pynacl-free independent path: 2B = B+B via affine add
    b2 = add(BASE, BASE)
    check(encode_point(b2) == small[2], "2B consistent")

    print("\n".join(report))
    print(f"\nBX  = {BX}")
    print(f"BY  = {BY}")
    print(f"D   = {D}")
    print(f"I   = {I}")

    # ---- 4. extra deterministic ed25519 vectors -------------------------
    extra = []
    for i in range(8):
        seed = hashlib.sha256(f"ygg-test-seed-{i}".encode()).digest()
        extra.append((seed.hex(), SigningKey(seed).verify_key.encode().hex()))

    # RFC 8032 / original ed25519 test vectors
    rfc = RFC8032
    for s, p in rfc:
        check(SigningKey(bytes.fromhex(s)).verify_key.encode().hex() == p,
              f"RFC8032 vector {s[:12]}...")

    # ---- 5. SHA-512 vectors ---------------------------------------------
    sha = []
    for size in [0, 1, 3, 31, 32, 33, 55, 56, 63, 64, 65, 111, 112, 119, 120,
                 127, 128, 129, 200, 1000]:
        msg = hashlib.sha256(f"sha512-msg-{size}".encode()).digest() * (size // 32 + 1)
        msg = msg[:size]
        sha.append((msg.hex(), hashlib.sha512(msg).hexdigest()))
    sha.append(("616263", hashlib.sha512(b"abc").hexdigest()))
    sha.append(("", hashlib.sha512(b"").hexdigest()))

    # ---- 6. field element vectors (add/sub/mul/square) ------------------
    # limbs are little-endian 10 limbs, even limbs 26 bits, odd 25 bits
    def limbs(v):
        out = []
        for i in range(10):
            out.append(v & (0x3ffffff if i % 2 == 0 else 0x1ffffff))
            v >>= 26 if i % 2 == 0 else 25
        assert v == 0
        return out

    fe_vecs = []
    rnd = __import__("random").Random(0xC0FFE)
    for _ in range(40):
        a = rnd.randrange(P)
        b = rnd.randrange(P)
        fe_vecs.append((a, b, (a + b) % P, (a - b) % P, (a * b) % P, (a * a) % P))

    # special values
    for a, b in [(0, 1), (1, 0), (P - 1, 2), (P - 2, P - 1), (18, 19), (1 << 250, 3)]:
        fe_vecs.append((a, b, (a + b) % P, (a - b) % P, (a * b) % P, (a * a) % P))

    # ---- 7. deterministic engine search vector --------------------------
    # CPU engine: seed = base24 || u32 lane || u32 attempt; find first z>=12
    base24 = bytes(range(1, 25))
    lanes = [0, 1]
    threshold = 12
    found = []
    for lane in lanes:
        for attempt in range(200000):
            seed = base24 + struct.pack("<I", lane) + struct.pack("<I", attempt)
            pub = SigningKey(seed).verify_key.encode()
            z = leading_zero_bits(pub)
            if z >= threshold:
                found.append((lane, attempt, seed.hex(), pub.hex(), z))
                break
    assert len(found) == len(lanes), "engine test vector search exhausted"

    # ---- 8. emit C++ header ----------------------------------------------
    def cxx_hex(h):
        return f'"{h}"'

    lines = []
    lines.append("// AUTO-GENERATED by scripts/gen_test_vectors.py -- do not edit.")
    lines.append("#pragma once")
    lines.append("#include <array>")
    lines.append("#include <cstddef>")
    lines.append("#include <string_view>")
    lines.append("")
    lines.append("namespace ygg_genkeys::test_vectors {")
    lines.append("")
    # curve constants
    lines.append(f'inline constexpr const char* kPrime = "{P}";')
    lines.append(f'inline constexpr const char* kD = "{D.to_bytes(32, "little").hex()}";')
    lines.append(f'inline constexpr const char* kI = "{I.to_bytes(32, "little").hex()}";')
    lines.append(f'inline constexpr const char* kBx = "{BX.to_bytes(32, "little").hex()}";')
    lines.append(f'inline constexpr const char* kBy = "{BY.to_bytes(32, "little").hex()}";')
    lines.append("")
    # small multiples
    lines.append("inline constexpr std::array<std::string_view, "
                 f"{len(small)}> kSmallMultiples = {{")
    for n, pt in small.items():
        lines.append(f"    /* {n}*B */ \"{pt.hex()}\",")
    lines.append("};")
    lines.append("")
    # key vectors: seed -> pub (+old repo secret/pub/ip triplets)
    # NOTE: std::array of aggregates needs the extra brace layer: = {{ ... }};
    lines.append("struct KeyAddrVector { std::string_view seed, pub, ipv6, subnet; };")
    lines.append("inline constexpr std::array<KeyAddrVector, "
                 f"{len(USER_VECTORS) + len(extra)}> kKeyAddr = {{{{")
    def subnet_text(sn):
        # 8-byte yggdrasil subnet -> zero-extended IPv6 text + /64
        return ipaddress.IPv6Address(bytes(sn) + b"\x00" * 8).compressed + "/64"
    for sec, pub, ip in USER_VECTORS:
        seed = sec[:64]
        a = addr_for_key(bytes.fromhex(pub))
        sn = subnet_for_key(bytes.fromhex(pub))
        ipv6 = ipaddress.IPv6Address(a).compressed
        lines.append(f"    {{\"{seed}\", \"{pub}\", \"{ipv6}\",")
        lines.append(f"     \"{subnet_text(sn)}\"}},")
    # extra seeds
    for s, p in extra:
        a = addr_for_key(bytes.fromhex(p))
        sn = subnet_for_key(bytes.fromhex(p))
        lines.append(f"    {{\"{s}\", \"{p}\",")
        lines.append(f"     \"{ipaddress.IPv6Address(a).compressed}\",")
        lines.append(f"     \"{subnet_text(sn)}\"}},")
    lines.append("}};")
    lines.append("")
    # RFC
    lines.append("inline constexpr std::array<std::array<std::string_view, 2>, "
                 f"{len(rfc)}> kRfc8032 = {{{{")
    for s, p in rfc:
        lines.append(f"    {{\"{s}\", \"{p}\"}},")
    lines.append("}};")
    lines.append("")
    # sha512
    lines.append("struct Sha512Vector { std::string_view msg, digest; };")
    lines.append("inline constexpr std::array<Sha512Vector, "
                 f"{len(sha)}> kSha512 = {{{{")
    for m, d in sha:
        lines.append(f"    {{\"{m}\", \"{d}\"}},")
    lines.append("}};")
    lines.append("")
    # field
    lines.append("struct FeVector { std::string_view a, b, sum, diff, prod, sq; };")
    lines.append("inline constexpr std::array<FeVector, "
                 f"{len(fe_vecs)}> kFe = {{{{")
    for a, b, s, d, p, sq in fe_vecs:
        lines.append(f"    {{\"{a}\", \"{b}\", \"{s}\", \"{d}\", \"{p}\", \"{sq}\"}},")
    lines.append("}};")
    lines.append("")
    # engine deterministic
    lines.append("inline constexpr std::array<unsigned char, 24> kEngineBase24 = {"
                 + ", ".join(str(b) for b in base24) + "};")
    lines.append(f"inline constexpr unsigned kEngineThreshold = {threshold};")
    lines.append("struct EngineHit { unsigned lane; unsigned attempt;"
                 " std::string_view seed, pub; unsigned zero_bits; };")
    lines.append("inline constexpr std::array<EngineHit, "
                 f"{len(found)}> kEngineHits = {{{{")
    for lane, attempt, seed, pub, z in found:
        lines.append(f"    {{{lane}, {attempt}, \"{seed}\", \"{pub}\", {z}}},")
    lines.append("}};")
    lines.append("")
    lines.append("}  // namespace ygg_genkeys::test_vectors")
    import os
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "tests", "vectors_gen.hpp")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote tests/vectors_gen.hpp ({len(lines)} lines)")
    for lane, attempt, seed, pub, z in found:
        print(f"engine hit lane={lane} attempt={attempt} z={z}")

def subnet_check_helper(ip, pk):
    """Return expected address hex derived from the textual IPv6 the old tests used."""
    import ipaddress
    return ipaddress.IPv6Address(ip).packed.hex()

if __name__ == "__main__":
    main()
