from pkg_resources import resource_filename

import numpy as np
import pandas as pd
from .codetables import validate_tables_nutrient_level, check_codes_used


class NutrientLevel(object):
    '''
     Class to calculate the NutrientLevel

     The used codetables can be overwritten by using the corresponding ct_*
     arguments.
    '''

    nodata = 255  # unsigned 8 bit type is used

    def __init__(self, ct_lnk_soil_nutrient_level=None, ct_management=None,
                 ct_mineralisation=None, ct_soil_code=None,
                 ct_nutrient_level=None):
        if ct_lnk_soil_nutrient_level is None:
            ct_lnk_soil_nutrient_level = resource_filename(
                "niche_vlaanderen",
                "system_tables/lnk_soil_nutrient_level.csv")
        if ct_management is None:
            ct_management = resource_filename(
                "niche_vlaanderen", "system_tables/management.csv")
        if ct_mineralisation is None:
            ct_mineralisation = resource_filename(
                "niche_vlaanderen",
                "system_tables/nitrogen_mineralisation.csv")
        if ct_soil_code is None:
            ct_soil_code = resource_filename(
                "niche_vlaanderen", "system_tables/soil_codes.csv")

        if ct_nutrient_level is None:
            ct_nutrient_level = resource_filename(
                "niche_vlaanderen", "system_tables/nutrient_level.csv")

        self.ct_lnk_soil_nutrient_level = \
            pd.read_csv(ct_lnk_soil_nutrient_level)
        self._ct_management = \
            pd.read_csv(ct_management).set_index("management")
        self._ct_mineralisation = pd.read_csv(ct_mineralisation)
        self._ct_nutrient_level = pd.read_csv(ct_nutrient_level)
        self._ct_soil_code = pd.read_csv(ct_soil_code)

        # convert the mineralisation to float so we can use np.nan for nodata
        self._ct_mineralisation["nitrogen_mineralisation"] = \
            self._ct_mineralisation["nitrogen_mineralisation"]\
                .astype("float64")

        inner = all(v is None for v in self.__init__.__code__.co_varnames[1:])
        validate_tables_nutrient_level(self.ct_lnk_soil_nutrient_level,
                                       self._ct_management,
                                       self._ct_mineralisation,
                                       self._ct_soil_code,
                                       self._ct_nutrient_level,
                                       inner=inner)

        # join soil_code to soil_name where needed
        self._ct_soil_code = pd.read_csv(ct_soil_code).set_index("soil_name")
        self._ct_mineralisation["soil_code"] = \
            self._ct_soil_code.soil_code[self._ct_mineralisation["soil_name"]]\
                .reset_index().soil_code
        self.ct_lnk_soil_nutrient_level["soil_code"] = \
            self._ct_soil_code.soil_code[
                self.ct_lnk_soil_nutrient_level["soil_name"]]\
            .reset_index().soil_code

    def _calculate_mineralisation(self, soil_code_array, msw_array):
        """
        Get nitrogen mineralisation for numpy arrays
        """
        orig_shape = soil_code_array.shape
        soil_code_array = soil_code_array.flatten()
        msw_array = msw_array.flatten()
        result = np.empty(soil_code_array.shape)
        result[:] = np.nan

        for code in self._ct_mineralisation.soil_code.unique():
            # We must reset the index because digitize will give indexes
            # compared to the new table.
            select = self._ct_mineralisation.soil_code == code
            table_sel = self._ct_mineralisation[select].copy()
            table_sel = table_sel.reset_index(drop=True)
            soil_sel = (soil_code_array == code)
            ix = np.digitize(msw_array[soil_sel], table_sel.msw_max,
                             right=True)

            result[soil_sel] = table_sel["nitrogen_mineralisation"].reindex(ix)

        result[msw_array == -99] = np.nan
        result = result.reshape(orig_shape)
        return result

    def _calculate(self, management, soil_code, nitrogen, inundation):
        """
        Calculates the nutrient level using previously calculated nitrogen
        """
        orig_shape = management.shape
        management_flat = management.flatten()
        soil_code_flat = soil_code.flatten()
        nitrogen_flat = nitrogen.flatten()
        inundation_flat = inundation.flatten()
    
        result = np.full(management_flat.shape, self.nodata, dtype=np.uint8)
    
        # Get unique combinations of management, soil_code, and inundation
        for mgmt in np.unique(management_flat):
            if mgmt == -99:
                continue
            for soil in np.unique(soil_code_flat):
                if soil == -99:
                    continue
                for inund in np.unique(inundation_flat):
                    if inund == -99:
                        continue
                
                    # Select rows from lookup table matching this combination
                    table_mask = ((self.ct_lnk_soil_nutrient_level.management == mgmt) & 
                                 (self.ct_lnk_soil_nutrient_level.soil_code == soil) & 
                                 (self.ct_lnk_soil_nutrient_level.inundation == inund))
                
                    if not table_mask.any():
                        continue
                    
                    table_subset = self.ct_lnk_soil_nutrient_level[table_mask].copy()
                    table_subset = table_subset.reset_index(drop=True)
                
                    # Select locations with this combination
                    location_mask = ((management_flat == mgmt) & 
                                   (soil_code_flat == soil) & 
                                   (inundation_flat == inund) &
                                   (~np.isnan(nitrogen_flat)))
                
                    if not location_mask.any():
                        continue
                
                    # Use digitize to find appropriate nitrogen ranges
                    nitrogen_subset = nitrogen_flat[location_mask]
                    ix = np.digitize(nitrogen_subset, table_subset.nitrogen_max, right=True)
                
                    # Assign nutrient levels
                    result[location_mask] = table_subset["nutrient_level"].reindex(ix).values
    
        # Handle nodata cases
        nodata_mask = ((management_flat == -99) | 
                       (soil_code_flat == -99) | 
                       (inundation_flat == -99) |
                       np.isnan(nitrogen_flat))
        result[nodata_mask] = self.nodata
    
        return result.reshape(orig_shape)

    def calculate(self, soil_code, msw, nitrogen_atmospheric, nitrogen_animal,
                  nitrogen_fertilizer, management, inundation):
        """
        Calculates the Nutrient level

        Calculates the nutrient level based on a number of numpy arrays.

        Parameters
        ==========
        soil_code: numpy.array
            Array containing the soil codes. Values must be present
            in the soil_code table. -99 is used as no data value.
        msw: numpy.array
            Array containing the mean spring waterlevel. numpy.nan is used as
            no data value
        nitrogen_atmospheric: numpy.array
            Array containing the atmospheric deposition of Nitrogen. numpy.nan
            is used as no data value
        nitrogen_animal: numpy.array
            Array containing the animal contribution of Nitrogen.numpy.nan
            is used as no data value
        nitrogen_fertilizer: numpy.array
            Array containing the fertilizer contribution of Nitrogen.numpy.nan
            is used as no data value
        management: numpy.array
            Array containing the management.
        inundation:
            Array containing the inundation values.

        """

        nitrogen_mineralisation = self._calculate_mineralisation(soil_code,
                                                                 msw)
        total_nitrogen = (nitrogen_mineralisation + nitrogen_atmospheric
                          + nitrogen_animal + nitrogen_fertilizer)
        nutrient_level = self._calculate(management, soil_code, total_nitrogen,
                                         inundation)
        return nutrient_level
