"""
Input validation module for uploaded datasets
Handles charset detection, schema validation, and data quality checks
"""
import io
import re
from typing import Optional, Tuple, List, Dict, Any
from enum import Enum
import logging
import pandas as pd
from pydantic import BaseModel, Field, validator
from fastapi import HTTPException, UploadFile

logger = logging.getLogger(__name__)


class DataQualityIssue(str, Enum):
    """Types of data quality issues"""
    ENCODING_ERROR = "encoding_error"
    MISSING_VALUES = "missing_values"
    DUPLICATE_ROWS = "duplicate_rows"
    DUPLICATE_COLUMNS = "duplicate_columns"
    INVALID_COLUMN_NAMES = "invalid_column_names"
    MIXED_TYPES = "mixed_types"
    CONSTANT_COLUMN = "constant_column"
    HIGH_CARDINALITY = "high_cardinality"
    OUTLIERS = "outliers"
    SCHEMA_MISMATCH = "schema_mismatch"


class ColumnSchema(BaseModel):
    """Schema definition for a single column"""
    name: str
    expected_type: str  # "numeric", "categorical", "datetime", "text", "boolean"
    required: bool = True
    nullable: bool = True
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[List[str]] = None
    regex_pattern: Optional[str] = None


class DatasetSchema(BaseModel):
    """Schema definition for a dataset"""
    columns: List[ColumnSchema]
    min_rows: int = 1
    max_rows: Optional[int] = None
    require_all_columns: bool = False


class ValidationResult(BaseModel):
    """Result of validation"""
    is_valid: bool
    errors: List[str] = []
    warnings: List[str] = []
    issues: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    suggested_schema: Optional[Dict] = None


class DatasetValidator:
    """Validates uploaded datasets"""
    
    ENCODINGS_TO_TRY = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1', 'ascii']
    MAX_PREVIEW_ROWS = 1000
    
    def __init__(self, max_size_mb: int = 100):
        self.max_size_bytes = max_size_mb * 1024 * 1024
    
    async def validate_upload(self, file: UploadFile) -> Tuple[pd.DataFrame, ValidationResult]:
        """
        Validate an uploaded file and return DataFrame with validation results
        """
        result = ValidationResult(is_valid=True)
        
        # Check file extension
        filename = file.filename or ""
        if not self._is_valid_extension(filename):
            result.is_valid = False
            result.errors.append(f"Invalid file extension. Allowed: .csv, .xlsx, .json, .parquet")
            raise HTTPException(status_code=400, detail=result.dict())
        
        # Read file content
        content = await file.read()
        await file.seek(0)  # Reset for potential re-read
        
        # Check file size
        if len(content) > self.max_size_bytes:
            result.is_valid = False
            result.errors.append(f"File too large. Maximum size: {self.max_size_bytes // (1024*1024)} MB")
            raise HTTPException(status_code=400, detail=result.dict())
        
        # Detect encoding and parse file
        df, encoding_used = self._read_file(content, filename)
        result.stats["encoding"] = encoding_used
        result.stats["file_size_bytes"] = len(content)
        
        # Validate the DataFrame
        result = self._validate_dataframe(df, result)
        
        return df, result
    
    def _is_valid_extension(self, filename: str) -> bool:
        """Check if file has valid extension"""
        valid_extensions = {'.csv', '.xlsx', '.xls', '.json', '.parquet'}
        ext = '.' + filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        return ext in valid_extensions
    
    def _read_file(self, content: bytes, filename: str) -> Tuple[pd.DataFrame, str]:
        """Read file content into DataFrame with encoding detection"""
        ext = '.' + filename.rsplit('.', 1)[-1].lower() if '.' in filename else '.csv'
        
        if ext == '.csv':
            return self._read_csv(content)
        elif ext in ['.xlsx', '.xls']:
            return pd.read_excel(io.BytesIO(content)), "binary"
        elif ext == '.json':
            return self._read_json(content)
        elif ext == '.parquet':
            return pd.read_parquet(io.BytesIO(content)), "binary"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")
    
    def _read_csv(self, content: bytes) -> Tuple[pd.DataFrame, str]:
        """Read CSV with automatic encoding detection"""
        # Try chardet first if available
        try:
            import chardet
            detected = chardet.detect(content[:10000])
            if detected['confidence'] > 0.7:
                self.ENCODINGS_TO_TRY.insert(0, detected['encoding'])
        except ImportError:
            pass
        
        last_error = None
        for encoding in self.ENCODINGS_TO_TRY:
            try:
                df = pd.read_csv(io.BytesIO(content), encoding=encoding)
                logger.info(f"Successfully read CSV with encoding: {encoding}")
                return df, encoding
            except (UnicodeDecodeError, UnicodeError) as e:
                last_error = e
                continue
            except Exception as e:
                last_error = e
                continue
        
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode file. Tried encodings: {self.ENCODINGS_TO_TRY}. Error: {last_error}"
        )
    
    def _read_json(self, content: bytes) -> Tuple[pd.DataFrame, str]:
        """Read JSON file"""
        for encoding in self.ENCODINGS_TO_TRY:
            try:
                text = content.decode(encoding)
                df = pd.read_json(io.StringIO(text))
                return df, encoding
            except:
                continue
        
        raise HTTPException(status_code=400, detail="Could not parse JSON file")
    
    def _validate_dataframe(self, df: pd.DataFrame, result: ValidationResult) -> ValidationResult:
        """Validate DataFrame structure and content"""
        
        # Basic stats
        result.stats["rows"] = len(df)
        result.stats["columns"] = len(df.columns)
        result.stats["memory_mb"] = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
        
        # Check for empty DataFrame
        if len(df) == 0:
            result.is_valid = False
            result.errors.append("Dataset is empty (no rows)")
            return result
        
        if len(df.columns) == 0:
            result.is_valid = False
            result.errors.append("Dataset has no columns")
            return result
        
        # Check column names
        invalid_cols = []
        for col in df.columns:
            if pd.isna(col) or str(col).strip() == '':
                invalid_cols.append(str(col))
        
        if invalid_cols:
            result.warnings.append(f"Found {len(invalid_cols)} unnamed/invalid columns")
            result.issues.append({
                "type": DataQualityIssue.INVALID_COLUMN_NAMES,
                "columns": invalid_cols
            })
        
        # Check for duplicate column names
        dup_cols = df.columns[df.columns.duplicated()].tolist()
        if dup_cols:
            result.warnings.append(f"Found duplicate column names: {dup_cols}")
            result.issues.append({
                "type": DataQualityIssue.DUPLICATE_COLUMNS,
                "columns": dup_cols
            })
        
        # Check for duplicate rows
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            dup_pct = round(n_duplicates / len(df) * 100, 2)
            result.warnings.append(f"Found {n_duplicates} duplicate rows ({dup_pct}%)")
            result.issues.append({
                "type": DataQualityIssue.DUPLICATE_ROWS,
                "count": int(n_duplicates),
                "percentage": dup_pct
            })
        
        # Check missing values
        missing_stats = {}
        for col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                missing_pct = round(missing_count / len(df) * 100, 2)
                missing_stats[str(col)] = {
                    "count": int(missing_count),
                    "percentage": missing_pct
                }
        
        if missing_stats:
            result.issues.append({
                "type": DataQualityIssue.MISSING_VALUES,
                "columns": missing_stats
            })
            
            high_missing = [col for col, stats in missing_stats.items() if stats["percentage"] > 50]
            if high_missing:
                result.warnings.append(f"Columns with >50% missing: {high_missing}")
        
        # Check for constant columns
        constant_cols = []
        for col in df.columns:
            if df[col].nunique() <= 1:
                constant_cols.append(str(col))
        
        if constant_cols:
            result.warnings.append(f"Found constant columns (no variance): {constant_cols}")
            result.issues.append({
                "type": DataQualityIssue.CONSTANT_COLUMN,
                "columns": constant_cols
            })
        
        # Generate suggested schema
        result.suggested_schema = self._infer_schema(df)
        
        result.stats["missing_values"] = missing_stats
        result.stats["dtypes"] = df.dtypes.astype(str).to_dict()
        
        return result
    
    def _infer_schema(self, df: pd.DataFrame) -> Dict:
        """Infer schema from DataFrame"""
        schema = {"columns": []}
        
        for col in df.columns:
            dtype = df[col].dtype
            col_schema = {
                "name": str(col),
                "inferred_type": str(dtype),
                "nullable": df[col].isna().any(),
                "unique_count": int(df[col].nunique()),
                "sample_values": df[col].dropna().head(5).tolist()
            }
            
            # Determine semantic type
            if pd.api.types.is_numeric_dtype(dtype):
                col_schema["semantic_type"] = "numeric"
                col_schema["min"] = float(df[col].min()) if not df[col].isna().all() else None
                col_schema["max"] = float(df[col].max()) if not df[col].isna().all() else None
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                col_schema["semantic_type"] = "datetime"
            elif pd.api.types.is_bool_dtype(dtype):
                col_schema["semantic_type"] = "boolean"
            else:
                # Check if it could be categorical
                if df[col].nunique() < min(50, len(df) * 0.1):
                    col_schema["semantic_type"] = "categorical"
                    col_schema["categories"] = df[col].dropna().unique().tolist()[:20]
                else:
                    col_schema["semantic_type"] = "text"
            
            schema["columns"].append(col_schema)
        
        return schema
    
    def validate_against_schema(self, df: pd.DataFrame, schema: DatasetSchema) -> ValidationResult:
        """Validate DataFrame against a predefined schema"""
        result = ValidationResult(is_valid=True)
        
        # Check row count
        if len(df) < schema.min_rows:
            result.is_valid = False
            result.errors.append(f"Dataset has {len(df)} rows, minimum required: {schema.min_rows}")
        
        if schema.max_rows and len(df) > schema.max_rows:
            result.is_valid = False
            result.errors.append(f"Dataset has {len(df)} rows, maximum allowed: {schema.max_rows}")
        
        # Check required columns
        df_cols = set(df.columns)
        for col_schema in schema.columns:
            if col_schema.required and col_schema.name not in df_cols:
                result.is_valid = False
                result.errors.append(f"Required column missing: {col_schema.name}")
                continue
            
            if col_schema.name in df_cols:
                col_result = self._validate_column(df[col_schema.name], col_schema)
                result.errors.extend(col_result.errors)
                result.warnings.extend(col_result.warnings)
        
        # Check for unexpected columns
        expected_cols = {c.name for c in schema.columns}
        extra_cols = df_cols - expected_cols
        if extra_cols and schema.require_all_columns:
            result.warnings.append(f"Unexpected columns found: {list(extra_cols)}")
        
        return result
    
    def _validate_column(self, series: pd.Series, schema: ColumnSchema) -> ValidationResult:
        """Validate a single column against schema"""
        result = ValidationResult(is_valid=True)
        col_name = schema.name
        
        # Check nullability
        if not schema.nullable and series.isna().any():
            result.errors.append(f"Column '{col_name}' contains null values but nulls are not allowed")
        
        # Check type
        if schema.expected_type == "numeric":
            if not pd.api.types.is_numeric_dtype(series):
                result.errors.append(f"Column '{col_name}' should be numeric")
        elif schema.expected_type == "categorical":
            if schema.allowed_values:
                invalid = set(series.dropna().unique()) - set(schema.allowed_values)
                if invalid:
                    result.errors.append(f"Column '{col_name}' has invalid values: {list(invalid)[:10]}")
        
        # Check range for numeric
        if schema.expected_type == "numeric" and pd.api.types.is_numeric_dtype(series):
            if schema.min_value is not None and (series.dropna() < schema.min_value).any():
                result.errors.append(f"Column '{col_name}' has values below minimum: {schema.min_value}")
            if schema.max_value is not None and (series.dropna() > schema.max_value).any():
                result.errors.append(f"Column '{col_name}' has values above maximum: {schema.max_value}")
        
        # Check regex pattern
        if schema.regex_pattern:
            pattern = re.compile(schema.regex_pattern)
            invalid = series.dropna().astype(str).apply(lambda x: not pattern.match(x))
            if invalid.any():
                result.warnings.append(f"Column '{col_name}' has {invalid.sum()} values not matching pattern")
        
        return result


# Schema mapping helper
class SchemaMapper:
    """Helps map source schema to target schema"""
    
    @staticmethod
    def suggest_mapping(source_schema: Dict, target_schema: DatasetSchema) -> Dict[str, str]:
        """Suggest column mapping from source to target"""
        mapping = {}
        source_cols = {c["name"]: c for c in source_schema.get("columns", [])}
        
        for target_col in target_schema.columns:
            best_match = None
            best_score = 0
            
            for source_name, source_info in source_cols.items():
                score = SchemaMapper._column_similarity(source_name, source_info, target_col)
                if score > best_score:
                    best_score = score
                    best_match = source_name
            
            if best_match and best_score > 0.5:
                mapping[target_col.name] = best_match
        
        return mapping
    
    @staticmethod
    def _column_similarity(source_name: str, source_info: Dict, target: ColumnSchema) -> float:
        """Calculate similarity score between source and target columns"""
        score = 0.0
        
        # Name similarity
        source_lower = source_name.lower().replace("_", " ")
        target_lower = target.name.lower().replace("_", " ")
        
        if source_lower == target_lower:
            score += 0.5
        elif source_lower in target_lower or target_lower in source_lower:
            score += 0.3
        
        # Type similarity
        source_type = source_info.get("semantic_type", "unknown")
        if source_type == target.expected_type:
            score += 0.5
        
        return score
    
    @staticmethod
    def apply_mapping(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
        """Apply column mapping to DataFrame"""
        # Reverse mapping: source -> target
        rename_map = {v: k for k, v in mapping.items()}
        return df.rename(columns=rename_map)


# Global validator instance
dataset_validator = DatasetValidator()
