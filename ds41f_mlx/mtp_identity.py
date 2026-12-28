"""MTP admission: installed execution identity, host compatibility, exact assets.

Build provenance and historical qualification are reported, never startup equality.
There is no local executable seal or checkout source authority.
"""
import argparse
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .config import load_runtime_config
from .mtp_setup import sha
from .mtp_profile import PROFILE, LIMITS, WEATHER
from .execution_identity import MANIFEST

CHECKPOINT_CACHE = Path(sys.prefix)/'share/ds41f-mtp/checkpoint-bytes.json'
# Flash-1017 revision retained for the historical R1 lane and the v1-v5 editions.
CHECKPOINT_REVISION = '1bae0e1088993b9b82de08f59de5be5a34e42170'
FLASH_1214_REVISION = '8108c1f477ea07125394e8be834696f6f9b13cfe'

CHECKPOINT = {'config.json':'8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879',
    'model.safetensors.index.json':'74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8',
    'tokenizer.json':'c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'}
# Flash-1214 keeps the tokenizer and model configuration bytes; its 48-shard
# weight layout changes the index and every shard digest.
CHECKPOINT_1214 = {**CHECKPOINT,
    'model.safetensors.index.json':'defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e'}
FLASH_1017_AUXILIARY = {'configuration.json':
    '563571360b3c5a4cf9b14b09732f686a8ed9da2d0dfcd1728d72140b4aeb1467'}
FLASH_1214_TEMPLATES = {'chat_template.jinja':
    'fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910'}


@dataclass(frozen=True)
class ImageCapability:
    """Ordinary Vision admission/capacity registered with an admitted variant.

    These are qualification claims, not numerical properties: the 1017/1214
    profile qualifies sequential per-image pixel validation, chunked per-segment
    embedding residency (sequential patch encoding without a cumulative fresh
    patch ceiling), and the historical patch discount; the original Flash
    profile retains aggregate fresh pixel and patch limits. A new numerical
    profile must declare this policy instead of inheriting behaviour from its
    name.
    """
    sequential_pixels: bool
    historical_patch_discount: bool
    sequential_patches: bool = False


@dataclass(frozen=True)
class CheckpointVariant:
    name: str
    revision: str
    numerics: str
    inventory_sha256: str
    vision: ImageCapability
    metadata: dict
    templates: dict = None
    auxiliary: dict = None

    def __post_init__(self):
        if self.templates is None:
            object.__setattr__(self, 'templates', {})
        if self.auxiliary is None:
            object.__setattr__(self, 'auxiliary', {})


IMAGE_FLASH = ImageCapability(sequential_pixels=False, historical_patch_discount=False, sequential_patches=False)
IMAGE_PRE_WOA = ImageCapability(sequential_pixels=True, historical_patch_discount=True, sequential_patches=True)


# Exact retained checkpoint inventories, not executable/source seals.
VARIANTS = {
    'flash': CheckpointVariant('flash', 'dba1be0a40aa45a94ad051997016db3960a90277',
        'flash-original-woa-v1', '2255235524fc9bece85f2cda7f002bb0e15fc4aa69f95e24b29b86f2a87a442b',
        IMAGE_FLASH, CHECKPOINT),
    'flash-1017': CheckpointVariant('flash-1017', CHECKPOINT_REVISION,
        'flash-1017-pre-woa-fp8-v1', '6f72f6259eae6d8ae64eb4d2c6707f9c6568b1b146e672f9a953570756c7c1d6',
        IMAGE_PRE_WOA, CHECKPOINT, auxiliary=FLASH_1017_AUXILIARY),
    'flash-1214': CheckpointVariant('flash-1214', FLASH_1214_REVISION,
        'flash-1017-pre-woa-fp8-v1', '795205505b90326f27c34209acc52bf565c092dcf63fe8d334124c6c690eafb2',
        IMAGE_PRE_WOA, CHECKPOINT_1214, templates=FLASH_1214_TEMPLATES),
}
DEFAULT_VARIANT = 'flash-1017'  # promoted only with a conforming Flash-1214 edition


def image_capability(profile=None):
    """Registered ordinary-Vision policy for the admitted numerical profile.

    Reads the variant registry, not a profile-name comparison: a profile that no
    variant declares fails closed instead of silently taking another's policy.
    """
    if profile is None:
        from .execution_identity import numerical_profile
        profile = numerical_profile()
    for variant in VARIANTS.values():
        if variant.numerics == profile:
            return variant.vision
    raise ValueError(f'unadmitted numerical profile: {profile}')


def historical_patch_discount_profile():
    """Numerical profile under which the historical image patch discount is qualified."""
    for variant in VARIANTS.values():
        if variant.vision.historical_patch_discount:
            return variant.numerics
    return None


def checkpoint_variant(authority):
    """Validate the package-fixed checkpoint/profile tuple; never infer or fall back."""
    variant = VARIANTS.get(authority.get('checkpoint_variant'))
    if variant is None or authority.get('numerics') != variant.numerics:
        raise ValueError('unapproved checkpoint variant/numerical profile')
    assets = authority.get('checkpoint', {})
    digest = hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()
    if digest != variant.inventory_sha256:
        raise ValueError('checkpoint inventory is not admitted for the selected variant')
    if authority.get('checkpoint_metadata') != {
            'tokenizer_config.json': '6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547'}:
        raise ValueError('unapproved checkpoint metadata authority')
    return variant

# Transferred from DeepSeek-V4.1-Flash-1017 at 166a211fa98f86f223aa346b67a4c5a16f775696.
# Shard names/sizes and model metadata are identical to the inherited authority.
FLASH_1017_HASHES = tuple('''
13bd121075f0b68cb7e8e8021a1011d42a81a83f557a2602fd9c07d52fddb0ec
43616eebd88dd4f1f1b642772356fc160478d1d9d04edd240431e7d065d2eda7
41611994fc9b27829b757d72257570d65a976fe65b8c6df8641adcd139d65ded
e8e901b3cb1ab46f32729c7eaab37bd774a09094f0a02c51a60e883f779f2c39
c5df71c02d6a22bcb20a0dbbcda9c6b65aa104f44415102a9a6a03bee92bb9de
a5d42afde2aee33619fb7a674b4c737c38d1f1d47a636a26f3edfb3b54164167
24856942add8f73f5e1fbaea1e9c9b6ff597fd1b4aa4651d789833dd3a5a2ab9
7bf5f7afb5d2bacad49feffb049989fb365d6dbf96986e76265bd7a7a3469564
e6ae47e9daca138fda8c04f833c8328eb21671c37d1c8e2c3f7a82aac26649f6
835e9a8b0a28cc571cb1cf9e6014b3d5eb84ac41990a8aa4519e1ac435d7e23c
5df968edefe59033e451ff8512bef57da2cf97b57b4e7a1380118489dd02915b
4f97bf292f58178ecdf593b55252a401d6e9102f18625a4fccc52b8ee57e7be0
1b8567854887396840eb5392ca763101308064a142cb36156159096e581659eb
e5ba6d7e4380728ad70b8208676075a898f80a64c3618060f1b81e4218a159d1
f4b29d936024e68f44fb14d0ffffb15b42b27be04b4a0296acdae695afa94c30
3aa67228351c80e708dab4ac7f6e56b19000649cce2cd655def3168a3de4115c
b704eec7b7aa1bad6c9d57fa7f61f2db28862e8e5fc2468fd9d872689c778c7d
1405cf03376739f46e72e6cdd4d404969f1b94c717bb01782a300e2fbbd17e29
a84beaded1913e8d6119ac111f25040c8ec42e59f200dbe04c3a991cac512669
038914f79cf5499da90f0bfb8e1b7761cc37d5f4dd132e2431a6d02c9fb9fdfe
2ba49f59c8cec144e41370f9f820f268899d0b5cd0501e881908ca65bccd2dc2
52f12cceca5e2fdd0191dfbd33b808b6c7ce844cf9351c119413c5ba3bcd28c8
d6e47e8b7147c64eb6619732694dda811e1a9f8af1894977919af9522724ca31
9d611d65374d37f5e02fdae14e680cb69bf55af8a8478802ac465b97c65be22b
8db532a7cbb23cd4b5aa775636ca13af95b758501290fb935074348f660a29cd
2d6d7261937d2a98c7398a55ed48dbf129d9b4f188aa9148e46ea9f720255115
8e76de6a5cdc7ac0923526d1c1a2e6459c55bbfa692793b29cdfe07b4f9fbc52
3c0e5ad6a4e8e811c1a55fd8f5b59c9fa329b241c671997c28fc7a01944d5a77
392a950bcb062b89f683abc52d49a17e92c66f80cd1cb6fb92b71091da75319b
0b44d1364e578fc26dc0cc86564e49a92871a51063fb7f2f3b51cb020de44ab0
d3230ffc32e11c5a34505c5acaeaff642aed5c770b297695e1f7a94071d361ac
96d284016ac885415859346d971c0de43bd9e7947337edfb53c34462866ef1d7
313953b3b6aaa6d4c60bbcfc177dda5d8d1380c9fe72d82560ba078f55278a8d
98eb27655774796bb3feadb35ec64a9849104b88c4c6ae7cabf6fc1ee317a056
4a321a28c048389039e4595641fe0b1f130428c61fc8f655545afe0083d37cd9
97c7910a8a14002dd941f45f6ddb2bd335eaf6fa05f4a76b2ff9285d6557b65d
d37ee013b805344619536e299c73adf92df03744aa0a242f2c5465590015e5be
7713bf7a78319eb1c6214b312e0a2da8cac88d77dce851d50f1113d78f8975a4
658a77d47d217995b9b78612e69ee0d0e33f6c2240f4ec629fecdca3ecb03f4c
6a9dbcc8d5894ba614b5e962764f45f6d0df7f14f1287b17f173d1f2cd762186
458308f08ed29b34850bd6b9d10bf769620729d3725c77f7bc0c1d14e01b47cc
3d283a4ed6eb2d5013bacc97c3500361926a3261957943434513304df52adfd7
4ae12b941c3facf8616ce62dd45bc6868076c2aeb82106f98123ea6c5bb64182
3e8ac315c2bcca3e83c5e6e25c5758a75c03732063a6ff0c1b0e24b9ff49f6e6
9c73b27c4343236790008979d5e0b565f687aa64440031b9e096fed1ab8039c5
1dccc19a3741972c661de734572dc7d4b899e6e99bfbdf3ae4e057c707e5b339
76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5
9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd
'''.split())

# DeepSeek-V4.1-Flash-1214 at revision 8108c1f4...; the HF LFS receipts of the
# 48 shards and their exact byte sizes, in shard-name order.
FLASH_1214_HASHES = tuple('''
17a6baca72a616b1de7f0764b0a28795d8478f4e87542b98a3255916963afab5
c388fc7b24d9ebb91ce7867ddb3209aa3f198313b0db24f9f393ede6f1b9ada6
d21bd1bb0ff01b653ff96d485b87cde9ad04d1d79dd9b601deb4a8c6ab3e9eab
df9647aaa1024f208a66fd2cbdab56988667a95570400642f5d89a79d5adc941
a9e7c1cb22dbd26e8445bbd0eca09fcfc3aa7b18da6ec61a12f7ff27fa7dd1d9
49d6fa14c06071d4cddd2968172b786c748f803ea0077e60123c257552153111
35b724ce3b1b892b623b4f12905d82a0334d823db60c631ff8473d574fe32d7b
d48a9f1e7bcbf5e3ea84cdfa5aea50f294dce0b940d4c886045db6edebee2854
3abbfa827334ceff204f34b96068d67f0495a08e0b9f3262229d90d9b9dc2ab7
dc7810691df8e6e93b3a64da50ca5d97ad4319b3bb846871a6dae1d487e3e7fa
38b50133df308b1d4d2a77f85d3ee26daf5fff2f1249eaa3dbe3ba364d2cfb5f
1b27622a7f1740771435df52274a57f3d7226b47c0b85966254457001064057c
035360a9e75f801a36cdc8d058a8fc50c4ac6fee870d00abb15c5d6b71bbf95b
902a296d88fcfd3ff2045ccaf4f6b4079383288ccd5f73d472771cde330fe79d
cb6b96588fc0d1d69c70522dd264fe7b82bf9815446c241a7cfd58355f5918c8
a3a0be365f5b8e2789fff0915aebbb3d091c26a25cfce172b9065650dd0ac7d4
c425b56d0f3fc631689c87df2d3bc2698f570cfa8da4b61106bdbb5d32fc4e05
ebc86dbca50f58b4913008f7c3c3b3069c98464c539e60c0d3bcb185852ef426
d4d69bff568a4a2c1d3381fabd6f6b473c5d942d53500fe6639e05ec2e5b4f20
f1d8459d40f458730329d52b1a2453c999129439e2f4716a267096f805f61503
ebb3febc8a9b83c6fd2a84d7374fc8657b48ef246e27c1aa009bbd6e408eba71
9cc069f5cbacfa90873483c0094f99e0f66a69b9d87c6065e9ff9c0e7135f528
e41cbabe3a0e796035d06a56a25800e7d1695f99ac23a46f651493b61fb0638f
93bee8dc4c173c30dd9088c07ec045e000d3db6b67b2085b6096917d26d2f174
ae6b2c82e2767ab5358c6f1d89bb18e1759a378c6ecf069131841d3a67949ba2
3d976961df8dea1e120b0b16954560e65e29075bd7ad2b9dcf604b4191292d44
37f8a31b4028620c4d13ba8456b06b7991e0b50f139a5d7373bfd68193d7a21c
d69164c929011de01fd056e00085aa2ebf0084306e150ced1bbcfd41c8bb1de8
71511f688a5cfa15a658c81b0f0df0edf53d3ae8ac3c54e83e4f3d874a913472
73831510b67f22b373741becaa685ee8080db9fadfac703704349601cbae7fc6
8f9680c45c0e87def7de7468b28d343b77af7a0ada07e10d1ade1dcfc88f1606
a13ade4ee9a7b4c6baa8d4a7bc204ed5b914fedbf6a7e45703f3fee4d319477d
a5211d61171414008446586a32192e49a1bd0f36e79e91ea549401c3e96ea241
979583c805734a65876758e27746b424d7f9c70c7809d50d20c853968d3aa72b
7049e2aa8f5794c49594f8bb701ed3411c11756927414afc4f666d4afd1b0089
cb01af9751c156588ccd9f0898ff361595e185cd9663b071a10037c5c752f133
e95b4431c7ea5829119b98d8d68426046106cad4b2ad5a493402f3c386624ee0
1edf55fee4499cff6fef73c341526c4bc6b76cf2ee20942f35bfa76734913bf6
53bd0e3ede2b51a2699ec143dd871fe3c6bd565c063585ab363cb2b2308036ab
376d9b32f3cd9de363dd0e66fb62b9cb4c6c1e3c0a7241cd7b5eeecbff66fb3e
71d18457aaf48c60dd75b32baf6f550530edc30f0d7505e2311d44cc8480708a
85330b69167dabf8e01c94210f2eec692a97c78709f5435610bc99b552c8e880
e9de22078362651dfacdf0ecebff2699c33653983446eef678b522227479dedc
bcd15715bae3ddf00fd24d85e3291785a61de8bedaf987edc0ee44c7ca70baf1
03776448a589f3c54040c13992d6861c9a97863c06f9e3e1e6594bc789b51d6e
2e165d944b2cbec1792e8187f938c2e14fdb4e8e38c6361b989050702e1914d1
d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf
56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead
'''.split())
FLASH_1214_BYTES = (
    148030088, 1323858272, 7415462408, 7415462408, 7431657144, 7415462408,
    7415462408, 7415462408, 7415462408, 7415462408, 7431657144, 7415462408,
    7415464752, 7415464752, 7415464752, 7415464752, 7431659496, 7415464752,
    7415464752, 7415464752, 7415464752, 7415464752, 7426416464, 7415464752,
    7415464752, 7415464752, 7421040776, 7415464752, 7415464752, 7415464752,
    7421040776, 7415464752, 7415464752, 7415464752, 7395337384, 7389761368,
    7389761368, 7389761368, 7395337384, 7389761368, 7389761368, 7389761368,
    1323837624, 2652728736, 2573998176, 2706402896, 101535150936, 101537926640,
)


def flash_1017_inventory(original):
    if len(original['shards']) != 48 or len(FLASH_1017_HASHES) != 48:
        raise ValueError('official 48-shard authority required')
    return dict(original, shards=[dict(s, source_revision=CHECKPOINT_REVISION, lfs_sha256=h)
                                  for s, h in zip(original['shards'], FLASH_1017_HASHES)])


def flash_1214_inventory(original):
    names = [f'model-{i:05d}-of-00048.safetensors' for i in range(1, 49)]
    if (len(original['shards']) != 48 or len(FLASH_1214_HASHES) != 48
            or len(FLASH_1214_BYTES) != 48
            or [s['name'] for s in original['shards']] != names):
        raise ValueError('official 48-shard authority required')
    return dict(original, metadata=CHECKPOINT_1214,
                shards=[dict(name=name, bytes=size, source_revision=FLASH_1214_REVISION,
                             lfs_sha256=digest)
                        for name, size, digest in zip(names, FLASH_1214_BYTES, FLASH_1214_HASHES)])


def admit_checkpoint(root, authority):
    """Admit exactly the package's selected official checkpoint, with full bytes.

    Optional HF receipts never substitute for verification. No variant detection,
    legacy fallback, or user-supplied inventory enrollment is permitted.
    """
    variant = checkpoint_variant(authority)
    assets = authority['checkpoint']
    metadata = {**variant.metadata, **authority['checkpoint_metadata']}
    names = {p.name for p in root.glob('*.json')}
    if names not in (set(metadata), set(metadata) | set(variant.auxiliary)):
        raise ValueError('unqualified checkpoint/tokenizer configuration files')
    observed = {name for name in ('chat_template.jinja', 'chat_templates') if (root/name).exists()}
    if observed != set(variant.templates):
        raise ValueError('unqualified checkpoint/tokenizer configuration files')
    checked = {**metadata,
               **{k: v for k, v in variant.auxiliary.items() if k in names},
               **variant.templates}
    for name, digest in checked.items():
        if sha(root/name) != digest:
            raise ValueError(f'unqualified checkpoint metadata: {name}')
    for shard in assets['shards']:
        receipt = root/'.cache/huggingface/download'/(shard['name']+'.metadata')
        if receipt.exists() and receipt.read_text().splitlines()[:2] != [variant.revision, shard['lfs_sha256']]:
            raise ValueError('unqualified checkpoint source revision/LFS metadata')
    if {p.name for p in root.glob('*.safetensors')} != {s['name'] for s in assets['shards']} or any(
            (root/s['name']).stat().st_size != s['bytes'] for s in assets['shards']):
        raise ValueError('unqualified checkpoint shard inventory/size')
    verify_checkpoint_bytes(root, assets)
    return assets


def config(host=None, port=None, *, profile=PROFILE):
    if profile not in (PROFILE, 'mtp-serving-v1'):
        raise ValueError('unknown MTP profile')
    allowed = {'DS41F_CHECKPOINT','DS41F_KV_ROOT','DS41F_HOST','DS41F_PORT',
               'DS41F_MAX_LIVE_SESSIONS','DS41F_TRACE_HISTORY_LIMIT',
               'DS41F_ENABLE_DIAGNOSTIC_ENDPOINTS','DS41F_MODEL_ID',
               'DS41F_DEFAULT_REASONING_EFFORT'}
    unknown = sorted(k for k in os.environ if
        (k.startswith('DS41F_') and k not in allowed) or k.startswith(('OMLX_','UVICORN_','DYLD_')))
    if unknown:
        raise ValueError(f'unqualified profile environment settings: {unknown}')
    if os.environ.get('WEB_CONCURRENCY', '1') != '1':
        raise ValueError('MTP requires one worker')
    if os.environ.get('DS41F_TRACE_HISTORY_LIMIT', '32') != '32':
        raise ValueError('MTP trace budget is fixed at 32')
    if os.environ.get('PYTHONPATH'):
        raise ValueError('PYTHONPATH unavailable in MTP')
    from .serving.production_sessions import ProductionSessions
    live_limit = 1 if profile == PROFILE else ProductionSessions.MAX_LIVE
    if os.environ.get('DS41F_MAX_LIVE_SESSIONS', str(live_limit)) != str(live_limit):
        raise ValueError(f'{profile} logical conversation retention is fixed at {live_limit}; execution remains single-active')
    cfg = load_runtime_config()
    host = host if host is not None else cfg.host
    port = port if port is not None else cfg.port
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('MTP requires a fixed port')
    if profile == PROFILE and host != '127.0.0.1':
        raise ValueError('MTP requires literal 127.0.0.1 and a fixed port')
    if cfg.enable_diagnostics or cfg.model_id != 'deepseek-v4.1-flash':
        raise ValueError('diagnostics/custom model configuration unavailable in MTP')
    spec = importlib.util.find_spec('omlx')
    if spec is None or not spec.origin:
        raise ValueError('install MTP execution dependencies first')
    parent = Path(spec.origin).resolve().parent.parent
    if not parent.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError('oMLX must be installed inside the selected environment')
    return replace(cfg, omlx_path=parent,
        recipe_path=Path(sys.prefix)/'share/ds41f-mtp/recipe', host=host, port=port,
        max_live_sessions=live_limit, trace_history_limit=32, mtp='ON', dspark='ON', speculative_decode='ON')


def qualified():
    return json.loads(MANIFEST.read_text())


def snapshot():
    from .execution_identity import inspect_payload
    authority, compatibility = inspect_payload()
    return dict(schema='ds41f.execution-identity.v2', profile=PROFILE,
                glm_profile=compatibility['glm_profile'], limits=LIMITS,
                checkpoint_variant=authority['checkpoint_variant'], numerics=authority['numerics'],
                tool=WEATHER, dependencies=authority['dependencies'],
                files=authority['files'], payloads=authority['payloads'],
                semantic_native=authority['semantic_native'], tokenizer_sha256=authority['tokenizer_sha256'])


def inspect(cfg, *, checkpoint=True):
    from .execution_identity import inspect_payload
    if checkpoint and not os.environ.get('DS41F_CHECKPOINT'):
        raise ValueError('DS41F_CHECKPOINT must explicitly identify the official external asset')
    authority, compatibility = inspect_payload()
    if authority['profile'] != 'mtp':
        raise ValueError('installed payload is not the MTP execution profile')
    hardware = subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    memory = int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True))
    if hardware != 'Apple M3 Ultra' or memory < 500_000_000_000:
        raise ValueError('MTP qualification requires M3 Ultra 512 GB class')
    assets = {}
    if checkpoint:
        assets = admit_checkpoint(cfg.checkpoint_path, authority)
        assets = dict(assets, verification='full-byte SHA256; installation cache only for unchanged file identity')
    actual = dict(schema='ds41f.execution-identity.v2', profile=PROFILE,
                  glm_profile=compatibility['glm_profile'], limits=LIMITS,
                  checkpoint_variant=authority['checkpoint_variant'], numerics=authority['numerics'],
                  tool=WEATHER, dependencies=authority['dependencies'],
                  files=authority['files'], payloads=authority['payloads'], semantic_native=authority['semantic_native'],
                  tokenizer_sha256=authority['tokenizer_sha256'])
    if checkpoint:
        # Paired state must never cross checkpoint or numerical-profile identities.
        actual['checkpoint'] = assets
    identity_digest = hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    return dict(status='PASS', profile=PROFILE, glm_profile=compatibility['glm_profile'], environment_valid=True,
                release_qualified=False, identity_sha256=identity_digest,
                config=cfg.to_json(), identity=actual, checkpoint=assets,
                build=authority['provenance'], compatibility=compatibility,
                hardware=dict(cpu=hardware, memory_bytes=memory),
                actual_origins={name:importlib.util.find_spec(name).origin for name in
                                ('ds41f_mlx','omlx','deepseek_recipe','deepseek_recipe._native','mlx_lm')})


def checkpoint_inventory(root):
    shards = []
    for p in sorted(root.glob('model-*.safetensors')):
        meta = root/'.cache/huggingface/download'/(p.name+'.metadata')
        lines = meta.read_text().splitlines() if meta.exists() else []
        if (len(lines) < 2 or lines[0] != CHECKPOINT_REVISION or len(lines[1]) != 64 or
                any(c not in '0123456789abcdef' for c in lines[1])):
            raise ValueError('qualified checkpoint source revision/LFS hash metadata required')
        shards.append(dict(name=p.name, bytes=p.stat().st_size, source_revision=lines[0], lfs_sha256=lines[1]))
    if len(shards) != 48 or len({s['source_revision'] for s in shards}) != 1:
        raise ValueError('official 48-shard source inventory required')
    return dict(metadata=CHECKPOINT, shards=shards,
                verification='metadata/source inventory only; weights not freshly rehashed')


def verify_checkpoint_bytes(root, assets):
    """Rehash once per installation/file identity; never trust arbitrary LFS metadata."""
    cache = CHECKPOINT_CACHE
    def file_identity(path):
        s = path.stat()
        return [str(path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    files = {s['name']:file_identity(root/s['name']) for s in assets['shards']}
    expected = {s['name']:s['lfs_sha256'] for s in assets['shards']}
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    if saved == dict(files=files, sha256=expected):
        return
    for name, digest in expected.items():
        h = hashlib.sha256()
        with (root/name).open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024), b''):
                h.update(chunk)
        if h.hexdigest() != digest or file_identity(root/name) != files[name]:
            raise ValueError(f'unqualified checkpoint bytes: {name}')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(dict(files=files, sha256=expected),sort_keys=True)+'\n')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inspect'])
    parser.parse_args(argv)
    print(json.dumps(inspect(config()),indent=2))


if __name__ == '__main__':
    main()
