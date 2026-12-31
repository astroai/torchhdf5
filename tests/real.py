"""Real files from several fields. All are public and need no login.

python tests/real.py FOLDER downloads them. The tests and the timings use them if TORCHHDF5_DATA names that folder.
"""

import hashlib
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

# Name, address, size, SHA-256, and what is in it.
FILES = [
    (
        "ligo.hdf5",
        "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/H-H1_GWOSC_4KHZ_R1-1126257415-4096.hdf5",
        130158262,
        "8ef8b762cff53b422429c474b1e35a6d9bfa86f3ed0c0d3e855f599781390a27",
        "gravitational waves: one long series, checksums and gzip",
    ),
    (
        "goes16.nc",
        "https://noaa-goes16.s3.amazonaws.com/ABI-L2-CMIPF/2024/180/18/OR_ABI-L2-CMIPF-M6C01_G16_s20241801800209_e20241801809517_c20241801809586.nc",
        89558228,
        "5d031a0c57f1d8697462dedce254157bfff9f1cc410de8d8e6b138282683829d",
        "weather satellite: a large image in small chunks, shuffle and gzip",
    ),
    (
        "oisst.nc",
        "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/202401/oisst-avhrr-v02r01.20240101.nc",
        1528923,
        "fd2f772cbe1633b20ab0c53ed76b874406f933bbd97062d611827c5d8a73bc4c",
        "sea temperature: netCDF-4 with dimensions",
    ),
    (
        "pbmc_1k.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_1k_v3/pbmc_1k_v3_filtered_feature_bc_matrix.h5",
        5360171,
        "8191f576550c1b449d03441b9eb098ee9f73fa82513d171ba87d31d551e3ffda",
        "genes in single cells: a sparse matrix, shuffle and gzip",
    ),
    (
        "pbmc_10k_raw.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_raw_feature_bc_matrix.h5",
        176440812,
        "aa61d225aa24c0ea1c7c36658cd0a51c9ffc49e94d71ac4d1a1985c27129d2bc",
        "the same, larger, with millions of names",
    ),
    (
        "mobilenet.h5",
        "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5",
        14536120,
        "3e195a2857356cfc092cbbb460beb2a5bce279015d7792598b8d3d9e451902e3",
        "weights of a neural network: many small datasets",
    ),
    (
        "fashion-mnist.hdf5",
        "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
        227528288,
        "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
        "vectors for searches: rows without chunks",
    ),
    (
        "toptag.h5",
        "https://zenodo.org/records/2603256/files/val.h5",
        347378076,
        "3abe6b0b7d98392695d1fcdd5486a6d4d886c285c4a05d547ac8525b60aaccd6",
        "particle physics: a table of pandas, blosc",
    ),
    (
        "neuropixels.nwb",
        "https://api.dandiarchive.org/api/assets/b717bbb9-0b0f-4e73-b3e0-8a8314cb2b87/download/",
        204150135,
        "219e156f2dd658d586f3714b3b0b8ad81662ba0df00c17e8561de9015b258acf",
        "signals of the brain: texts, references and lists of different lengths",
    ),
    (
        "patchclamp.nwb",
        "https://api.dandiarchive.org/api/assets/f4e85950-cc74-4e6c-9cd5-63e63fe2d33a/download/",
        20010888,
        "70d7771b38bdf581c09d4bb87743240a5f208e4864b7b9fa69a6f180a75e8ffd",
        "currents of single nerve cells: hundreds of groups",
    ),
    (
        "robomimic.hdf5",
        "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/test/test_v15.hdf5",
        106494592,
        "fc880f4ff23c1c4d08d3fde0b4bf2b36c9bd3cacec179e58ca23e50865dde452",
        "robots: many episodes with pictures",
    ),
    (
        "voyager.h5",
        "http://blpd0.ssl.berkeley.edu/Voyager_data/Voyager1.single_coarse.fine_res.h5",
        50549227,
        "c9a9a54f4140e3754ffb2455fae4eeb2eb70c8207123116ee953e4fce15c36ac",
        "radio waves of Voyager 1, from Breakthrough Listen: bitshuffle with lz4",
    ),
    (
        "gwtc4-posterior.h5",
        "https://zenodo.org/records/23689054/files/IGR-Lurkers-v1-GW230823_142524_PEDataRelease.h5",
        17134694,
        "3f0f67c1fc9428a277dc343acc63e86ffdd4299f9bdc4b9b310b7bf741367266",
        "gravitational waves: samples of what may have merged, tables of text and numbers",
    ),
    (
        "gwtc6-search.hdf5",
        "https://zenodo.org/records/24406545/files/IGWN-GWTC6p0-31a88669f_20-SearchSummaryTable.hdf5",
        1024607,
        "e652c473b876aa982f9c03017947c70c7ceb061b218c54d7f7b97b4681edbb4d",
        "gravitational waves: tables with lines of all candidates",
    ),
    (
        "black-holes.h5",
        "https://zenodo.org/records/14999310/files/NRSur7dq2.h5",
        11301256,
        "af28e7b2c9c35f9a73aafafbe9b77fb5930817440b083bab61b22a92f518640e",
        "a model of black holes that merge: 3,112 small datasets",
    ),
    (
        "black-holes-complex.h5",
        "https://zenodo.org/records/22262339/files/NRHJSur3dq8_AdA_v3.h5",
        15734472,
        "c0ca99222f8972e3d13f8273782e37fe84292ef9741e06893d2a7f18ff549a1a",
        "another one, with complex numbers",
    ),
    (
        "quintet.hdf5",
        "https://zenodo.org/records/7680/files/konstantopoulos_SQ_spectra.hdf5",
        1564214,
        "a832f55877cfc28d4dfe3bd0b7ffcd546fedc9168f819c164a37f7230c830175",
        "spectra of Stephan's Quintet",
    ),
    (
        "clustering.hdf5",
        "https://zenodo.org/records/17831718/files/bgs3_118_hsc.hdf5",
        3916736,
        "7460e91a769b0253bbd41728791e53261fb89cb535fc865ae3d705b8b7ea8465",
        "clusters of galaxies: a table with arrays in its columns",
    ),
    (
        "weak-lensing.hdf5",
        "https://zenodo.org/records/5259075/files/s16a_weak_lensing_medium_comoving_precompute.hdf5",
        31143490,
        "da3b548439ad5f053c4495f8ff3a8438fefb30d9abdb44358b608ac8d0f8045d",
        "weak lensing: tables with many columns",
    ),
    (
        "wallaby.hdf5",
        "https://zenodo.org/records/8345238/files/mocksky_wallaby_micro_4.hdf5",
        29301660,
        "bc6a2b99cb1b3b28d87d720eb8aa2602c8f735711035a5f9f8cfbe31469c8feb",
        "galaxies in a simulated sky",
    ),
    (
        "dispersion.hdf5",
        "https://zenodo.org/records/21430626/files/Konietzka2025_DMmap_trapezoidal_v2.hdf5",
        16806256,
        "5f1dfedba79410926beba9d89600d59bfcd4c51bf05fca30b06f5bce08b4d09b",
        "dispersion of fast radio bursts: a map of a simulated sky",
    ),
    (
        "lenses.hdf5",
        "https://zenodo.org/records/23681178/files/sis_sb1_inference.hdf5",
        7206144,
        "26ddfacb76d981c808f1694acf0fce13d57b09c94358bc88625e9547e1a3cdcc",
        "lenses of Euclid: samples in long arrays",
    ),
    (
        "vela.h5",
        "https://zenodo.org/records/4250801/files/kb_database_2016-09-18.h5",
        6113361,
        "5450642a6faf5b68acc245e22f965a5df1a5e147f887ed7a68d8cfb4cdc2ac39",
        "single pulses of the Vela pulsar: tables of pandas and PyTables",
    ),
    (
        "pandora.h5",
        "https://zenodo.org/records/23990909/files/pandora_simulated_observations_12hr_bins.h5",
        3744200,
        "ec6710471f96297153e7ca7e5c52a1d412c9c514e00b3712072957830c564ad5",
        "planets of other stars, as the telescope Pandora will see them",
    ),
    (
        "solar-burst.h5",
        "https://zenodo.org/records/10014974/files/sc3_lvl3_20220827_Utah.h5",
        13801456,
        "e91c00784b2fb970001c57e749355080c5de4b5a4e493a5955a2e91b8ef5c17e",
        "a radio burst of the sun, seen by satellites of GPS: 1,155 datasets",
    ),
    (
        "solar-wind.h5",
        "https://zenodo.org/records/4579821/files/ApJ_SB_Database.h5",
        1379096,
        "9aff2e37e4c5407f6ba9330f0a8a1dbe8aeaca7ffe6b6b98486b15b6868ee8aa",
        "the solar wind at the Parker Solar Probe",
    ),
    (
        "ozone.he5",
        "https://zenodo.org/records/4110053/files/OSIRIS-Odin_L2-O3-Limb-MART_v5-07_2001m1206.he5",
        566333,
        "b9d46394ab13d21e29b8f960e9d7fefdd224640975696071c4aa44bba9bebc96",
        "ozone from a satellite: HDF-EOS5",
    ),
    (
        "monoxide.he5",
        "https://zenodo.org/records/15501313/files/MOPITT_05_MAY_V9J_2002_2021_SD.he5",
        24728544,
        "6a87674c127f0f12fa3ca78902318c6bd3a2e8aea9e0f5c4e6d0a379e31bd078",
        "carbon monoxide from a satellite, with gzip",
    ),
    (
        "valence.nxs",
        "https://zenodo.org/records/15805533/files/Data%20Collection_Valence.nxs",
        31911518,
        "f4e8db9840a7e2cfb3688b16e49799ffbc722d4868c63460bd70da7295e2f645",
        "electrons at a synchrotron: NeXus with 4,014 datasets",
    ),
    (
        "magnets.nxs",
        "https://zenodo.org/records/13819444/files/Fig2b.nxs",
        231480,
        "5e092fd58c18b6a1af168c548afe5503a63019b7bdb9aa56e69cc84214823372",
        "magnets at a laser: NeXus",
    ),
    (
        "ptychography.cxi",
        "https://zenodo.org/records/23466616/files/image_20260327_9233_reconstructed_run76.cxi",
        19636958,
        "6f424ec05cc3910fe4e08a1288587a8275385c9992c203c5b1e943efaee0dc96",
        "X-ray images: CXI with a virtual dataset, bool and complex numbers",
    ),
    (
        "steel.emd",
        "https://zenodo.org/records/13893137/files/2017%201x%200.5h%20STEM%20HAADF%203.70%20Mx%200005.emd",
        8978926,
        "36513e292f9f90044f3ec88825a4953046ef2c27b5988c9959f67dc9eeed2e2d",
        "an electron microscope of Thermo Fisher: lists of texts",
    ),
    (
        "cells.ims",
        "https://zenodo.org/records/18473314/files/HEK_DDX6_tracked.ims",
        13157458,
        "7e094fe8e38d95dea866de93b398ec8fab6cf0c830e36186571e3094b557cf6e",
        "a light microscope: Imaris, with texts of single letters",
    ),
    (
        "cells.h5ad",
        "https://zenodo.org/records/18388645/files/cellphonedb.h5ad",
        1506031,
        "43a79f87fdd51de9d2e21cc3fc1d98c8098931d1b3022925fa465606fc5e5717",
        "genes in single cells: AnnData",
    ),
    (
        "skin.loom",
        "https://zenodo.org/records/6245944/files/fibroblasts_sorted_bulk_RNAseq.loom",
        3807883,
        "2506d80c24c28f0a313a9d6a4f0e5ced8b88ddd39619676ff1d1713fe01429d4",
        "genes in single cells: Loom",
    ),
    (
        "molecule.h5",
        "https://zenodo.org/records/3525951/files/pure_2nip_pmi_out.opmd.h5",
        11954104,
        "542f3d986fe5a3cfe7aca9d814a9b1fc64487fbc98662b14983a5c6e474c5c7f",
        "how atoms move: openPMD with 1,001 groups",
    ),
    (
        "EagleDistributed.hdf5",
        "https://virgodb.cosma.dur.ac.uk/swift-webstorage/IOExamples/ssio_ci_05_2026/EagleDistributed.hdf5",
        775883,
        "56f1bde28675ec792efad3e24d23aeed75b2c0f2fe513c28e12b77f736070c3a",
        "galaxies of the SWIFT code: 160 virtual datasets of the next two files",
    ),
    (
        "eagle_0025.0.hdf5",
        "https://virgodb.cosma.dur.ac.uk/swift-webstorage/IOExamples/ssio_ci_05_2026/eagle_0025.0.hdf5",
        43131378,
        "e9a12cd53993ff995808be4c3dd781978785494a3b1f600c2b0f941faf9f37b5",
        "the first part of these galaxies",
    ),
    (
        "eagle_0025.1.hdf5",
        "https://virgodb.cosma.dur.ac.uk/swift-webstorage/IOExamples/ssio_ci_05_2026/eagle_0025.1.hdf5",
        110692966,
        "f2887159d30e136a86841b0a8f04f641fe9f6780588d5e8c623bdac6142383cf",
        "the second part of these galaxies",
    ),
]
# Packed ones, which only some tests know.
PACKED = [
    (
        "mat_io-1.0.2.tar.gz",
        "https://files.pythonhosted.org/packages/fb/01/f4f90001f6bdd2b92d5bbbd4b451e3125ef6a3a6bcd94f180463595c344d/mat_io-1.0.2.tar.gz",
        671266,
        "915f542b40c10aa6bac59e5cfefe86b3d5d7244dcc34728008e7a8fa5839928d",
        "files that MATLAB has written, with all of its classes",
    ),
    (
        "gdalautotest-3.11.0.tar.gz",
        "https://download.osgeo.org/gdal/3.11.0/gdalautotest-3.11.0.tar.gz",
        18548070,
        "121cc8c0e4b1223f511b0e0ed0fd9706d55656e5b15e75cdf5d5d36913f26c45",
        "the files with which GDAL tests: satellites, sea maps and netCDF",
    ),
    (
        "tables-3.12.0.tar.gz",
        "https://files.pythonhosted.org/packages/eb/c8/cc5e5d7758368367ca4cb289677becec57df72c76d8ec2cf77600e2aef6b/tables-3.12.0.tar.gz",
        6266164,
        "68bbb72963564b4caf4716e97fac7c809430a6a2b0928a3667eb8e97140f19fa",
        "those of PyTables, from its first versions on",
    ),
    (
        "pyfive-1.3.1.tar.gz",
        "https://files.pythonhosted.org/packages/c6/d8/887db703cb0b3901015e2756d3a7fc3a999340373f1e08b82a15c437bee8/pyfive-1.3.1.tar.gz",
        76307854,
        "61caceaa2e41bdc3a28068cf722af64b57d50315da8001e20d38d206d5979bc1",
        "those of pyfive",
    ),
    (
        "yt-ActiveParticleCosmology.tar.gz",
        "https://yt-project.org/data/ActiveParticleCosmology.tar.gz",
        75607307,
        "6a52b6539db12f29c4e4209705ffa823bb8027f65bf9431cf068d3ffdb28f55e",
        "the first galaxies of the Enzo code: 5,000 datasets, links to other files",
    ),
    (
        "yt-EAGLE_6.tar.gz",
        "https://yt-project.org/data/EAGLE_6.tar.gz",
        70526976,
        "234309547fdce3f68e0399bc6f565364ec3bdd1887ce4e414071e55654157652",
        "galaxies of the EAGLE project: shuffle, gzip and checksums",
    ),
    (
        "yt-athenapk_cluster.tar.gz",
        "https://yt-project.org/data/athenapk_cluster.tar.gz",
        1418463,
        "95f641b31cca00a39fa728be367861db9abc75ec3e3adcd9103325f675d3e9c1",
        "a cluster of galaxies of the AthenaPK code",
    ),
    (
        "yt-c5.tar.gz",
        "https://yt-project.org/data/c5.tar.gz",
        4620702,
        "db007304b128472d2439c946a8169f5cc00e0701bbcda18012e1beb8cd30dba6",
        "a reactor for the MOAB library: named types, enumerations and arrays",
    ),
    (
        "yt-cm1_tornado_lofs.tar.gz",
        "https://yt-project.org/data/cm1_tornado_lofs.tar.gz",
        4534367,
        "7a84f688b363b79d2ac7bf53d1a963f01d07926a0d268e4163ba87ea81699706",
        "a tornado of the CM1 code: netCDF",
    ),
    (
        "yt-GDFClumps.tar.gz",
        "https://yt-project.org/data/GDFClumps.tar.gz",
        95129,
        "d9d81f934bdc8e1459bb04471fdcafcea2c2600d326e20a3d922b4c148f7783b",
        "clouds of gas in the format of yt",
    ),
]


def paths(files=FILES):
    """The files that are there."""
    folder = os.environ.get("TORCHHDF5_DATA")
    return [path for file in files if (path := Path(folder, file[0])).is_file()] if folder else []


def packed(name):
    """The archive with this name, or None."""
    return next((path for path in paths(PACKED) if path.name.startswith(name)), None)


def unpacked(name, folder):
    """The HDF5 files of an archive, with the folders in which they are there."""
    with tarfile.open(packed(name)) as archive:
        for part in archive:
            if not part.isfile():
                continue
            head = archive.extractfile(part).read(8200)
            # What a program wants to have in front of a file is 512 bytes long, or twice that, and so on.
            if any(head[place : place + 8] == b"\x89HDF\r\n\x1a\n" for place in (0, 512, 1024, 2048, 4096, 8192)):
                archive.extract(part, folder, filter="data")
                yield Path(folder, part.name)


def fetch(folder):
    """Downloads what is not there yet. The answer is how many files it could not get."""
    folder, failed = Path(folder), 0
    folder.mkdir(parents=True, exist_ok=True)
    for name, address, size, checksum, _ in FILES + PACKED:
        path = folder / name
        if path.is_file() and path.stat().st_size == size:
            continue
        print(f"{name}: {size / 1e6:.0f} MB", flush=True)
        try:
            fetch_one(path, address, checksum)
        except OSError as error:
            print(f"{name}: not there, {error}", file=sys.stderr, flush=True)
            failed += 1
        time.sleep(1)  # Zenodo wants no more than that
    return failed


def fetch_one(path, address, checksum):
    # Some servers turn away the name that Python gives itself.
    request = urllib.request.Request(address, headers={"User-Agent": "tests/1.0"})
    part, seen = path.with_suffix(".part"), hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as source, part.open("wb") as out:
            while block := source.read(1 << 20):
                seen.update(block)
                out.write(block)
        if seen.hexdigest() != checksum:
            raise OSError(f"the file at {address} is not the one that was tested")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    sys.exit(min(fetch(sys.argv[1]), 1))
