"""Unit tests for the Sage readers."""

from io import StringIO

import pandas as pd
import pytest

from alphabase.psm_reader.keys import PsmDfCols
from alphabase.psm_reader.sage_reader import SageReaderTSV

SAGE_TSV = """psm_id	filename	scannr	peptide	stripped_peptide	proteins	num_proteins	rank	is_decoy	expmass	calcmass	charge	peptide_len	missed_cleavages	isotope_error	precursor_ppm	fragment_ppm	hyperscore	delta_next	delta_best	rt	aligned_rt	predicted_rt	delta_rt_model	ion_mobility	predicted_mobility	delta_mobility	matched_peaks	longest_b	longest_y	longest_y_pct	matched_intensity_pct	scored_candidates	poisson	sage_discriminant_score	posterior_error	spectrum_q	peptide_q	protein_q	reporter_ion_intensity
5032	60_3.mzML	controllerType=0 controllerNumber=1 scan=36367	LPIGDVATQYFADR	LPIGDVATQYFADR	sp|Q99832|TCPH_HUMAN	1	1	False	1564.7886	1564.7885	2	14	0	0.0	0.07801074	3.779504	47.841354	47.841354	0.0	57.77905	0.69755405	0.6982606	0.00070655346	0.0	0.0	0.0	14	2	11	0.78571427	53.4955	650	-11.393467	1.4494852	-116.618454	2.6009155e-05	0.00021067557	0.0007049733
83246	60_3.mzML	controllerType=0 controllerNumber=1 scan=36513	LPIGDVATQYFADR	LPIGDVATQYFADR	sp|Q99832|TCPH_HUMAN	1	1	False	1564.7881	1564.7885	2	14	0	0.0	0.23403226	1.8019745	53.468285	24.098793	0.0	20.148993	0.69816566	0.6982606	9.49502e-05	0.0	0.0	0.0	17	5	11	0.78571427	52.221935	1063	-14.478454	1.4107668	-103.023895	2.6009155e-05	0.00021067557	0.0007049733
"""


def test_sage_reader_keeps_rt_in_minutes():
    """Sage writes `rt` in minutes (scan start times in seconds are divided by 60 when reading the raw data)."""
    reader = SageReaderTSV(mp_process_num=1)
    reader.import_file(StringIO(SAGE_TSV))

    rt = reader.psm_df[PsmDfCols.RT].sort_values().to_numpy()
    expected_rt = pd.read_csv(StringIO(SAGE_TSV), sep="\t")["rt"].sort_values()

    assert rt == pytest.approx(expected_rt.to_numpy())
