"""Install the official TabPFN v1 checkpoint into an isolated v1 environment."""
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlopen

package = distribution("tabpfn")
if package.version != "0.1.11":
    raise SystemExit("Use the isolated tabpfn==0.1.11 environment")
path = Path(package.locate_file("tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt"))
expected = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"
if not path.exists():
    url = "https://github.com/PriorLabs/TabPFN/raw/refs/tags/v1.0.0/tabpfn/models_diff/" + path.name
    with urlopen(url, timeout=180) as response:
        content = response.read()
    if sha256(content).hexdigest() != expected:
        raise ValueError("Unexpected checkpoint digest")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as output:
        output.write(content)
if sha256(path.read_bytes()).hexdigest() != expected:
    raise ValueError("Existing checkpoint digest mismatch")
print("TabPFN v1 checkpoint verified")
