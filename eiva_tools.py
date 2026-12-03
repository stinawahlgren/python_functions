import xarray as xr
import numpy as np
import cartopy.crs as ccrs
import matplotlib.pyplot as plt


def eiva_xyz2xarray(df, var='depth', lon='lon', lat='lat', utm_zone=13, southern_hemisphere=True, debug_plots=True):
    """
    Function for convert gridded xyz-data from eiva (essentially a point-cloud with longitude, latitude and depth, 
    but in a special order) to an xarray dataset. Note: need to have the same UTM parameters as was used in the 
    gridding to work correctly. Check that this is correct by looking at the debug plot.

    Parameters:
        df  : pandas.DataFrame with columns with longitude, latitude and depth (or another variable)
        var : Name of the depth variable
        lon : Name of the longitude column
        lat : Name of the latitude column
        utm_zone : UTM-zone used by EIVA. Passed to cartopy.crs.UTM
        southern_hemisphere : (True/False) Passed to cartopy.crs.UTM
        debug_plots : (True/False) If truem figures will be generated along the way.
    """ 
    
    # EIVA data is gridded in UTM zone projections, so we first convert the data back to that
    (x,y) = lola2utm(df[lon], df[lat], utm_zone, southern_hemisphere=southern_hemisphere)
    if debug_plots:
        plt.scatter(x,y,s=1)
        plt.title(f'Projected to UTM zone {utm_zone} \nGridding should be aligned with axes')
        plt.grid(alpha=0.2, zorder=-10)
        plt.gca().set_aspect('equal')
    
    # Create coordinates in x,y
    x_step, y_step = get_step(x, y)
    x_coord = xr.DataArray(make_grid(x, step=x_step), dims='x')
    y_coord = xr.DataArray(make_grid(y, step=y_step), dims='y')
    
    # Create data variable
    data = xr.DataArray(np.empty([y_coord.shape[0], x_coord.shape[0]]).fill(np.nan),
                        coords = [y_coord, x_coord]).astype(float).rename(var)
    
    """
    There is probably a better way to do this, but I couldn't figure out
    how to do essentially this:
    data.sel(x=x,y=y, method='nearest')=df[var]
    """
    for (xi,yi,val) in zip(x,y,df[var]):
        temp = data.sel(x=xi,y=yi, method='nearest')
        data.loc[{'x':temp.x, 'y':temp.y}] = val
    
    
    # Longitude and latitude
    (X,Y) = np.meshgrid(x_coord, y_coord)
    lon_grid, lat_grid = utm2lola(X,Y,utm_zone)   
    longitude = xr.DataArray(lon_grid, coords = [y_coord, x_coord]).rename(lon)
    latitude  = xr.DataArray(lat_grid, coords = [y_coord, x_coord]).rename(lat)
    
    # Combine to one dataset
    return xr.merge([data, longitude, latitude])

def lola2utm(lon, lat, zone, southern_hemisphere=True):
    """ 
    Convert from longitude/latitude to UTM projection
    Returns tuple (x,y)
    """
    utm_proj = ccrs.UTM(zone=zone, southern_hemisphere=southern_hemisphere)
    pts = utm_proj.transform_points(ccrs.PlateCarree(), lon, lat)
    x, y = pts[..., 0], pts[..., 1]
    return (x,y)

def utm2lola(x, y, zone, southern_hemisphere=True):
    """ 
    Convert from UTM projection to longitude/latitude 
    Returns tuple (lon, lat)
    """
    utm_proj = ccrs.UTM(zone=zone, southern_hemisphere=southern_hemisphere)
    pts = ccrs.PlateCarree().transform_points(utm_proj, x, y)
    lon, lat = pts[...,0], pts[...,1]
    return (lon, lat)

def find_breaking_points(var):
    """
    Find where "new lines" begin in gridded xyz-data from eiva
    """
    step = np.median(np.diff(var))
    if step>0:
        breaking_points = list(np.where(np.diff(var)<0)[0])
    else:
        breaking_points = list(np.where(np.diff(var)>0)[0])
    breaking_points.insert(0,0)  
    return breaking_points

def get_step(x, y):
    """
    Find step size of grid in gridded xyz-data from eiva
    """
    x_step = np.median(np.diff(x))
    y_step = np.median(np.diff(y[find_breaking_points(x)]))
    return(x_step, y_step)

def make_grid(x, step=1):
    """
    Make a 1d grid spanning the values in x
    """
    x_min = step*np.floor(np.min(x)/step)
    x_max = step*np.ceil(np.max(x)/step)
    return np.arange(x_min, x_max, step)
