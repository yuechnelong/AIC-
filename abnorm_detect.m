function [y, index_ab_unique] = abnorm_detect(x1, label_index, detect_label)
% Sliding Window Isolation Forest Outlier Detection
% Based on paper Section 3.2.1: Segmented adaptive isolation forest detection
% 
% Inputs:
%   x1 - Original data matrix
%   label_index - Feature names/cell array of labels
%   detect_label - Detection method flag (must be 5 for sliding window method)
% Outputs:
%   y - Data after outlier removal
%   index_ab_unique - Indices of detected outliers

rng(1)

% =========================================================================
% Sliding Window Isolation Forest Outlier Detection
% As described in paper Section 3.2.1:
% 1. Data preprocessing and outlier correction (sliding window median)
% 2. Key feature selection (highest correlation with target)
% 3. Segment-wise adaptive isolation forest detection (10 segments)
% 4. Boundary point extraction and anomaly classification
% 5. Dynamic boundary construction and final anomaly determination
% =========================================================================

if detect_label == 5

    % Step 1: Data preprocessing and outlier correction
    % Sliding window median strategy with window size = 15 (as per paper)
    data1 = fillmissing(x1, 'linear');  % Linear interpolation for missing values
    
    % Outlier detection and correction using moving median with window size 15
    % Identifies points deviating by more than 3 times MAD (Median Absolute Deviation)
    [B_data, TF, L, U, C] = filloutliers(data1(:, :), "clip", "movmedian", 15);
    data_new = B_data;
    
    % Visualization: Compare original and filled data (first 10% of samples)
    figure
    index_set = 1:ceil(size(data1, 1) / 10);
    plot(data1(index_set, end))
    hold on
    plot(B_data(index_set, end), "o-")
    hold on
    legend("Original Data", "Filled Data")
    title('Sliding Window Median Correction (Window Size = 15)')
    xlabel('Sample Index')
    ylabel('Value')
    
    % Step 2: Key feature selection and extreme anomaly filtering
    % Standardize data for correlation analysis
    data_new = zscore(data_new);
    
    % Compute correlation matrix to find feature with highest correlation to target
    cor_R2 = corrcoef(data_new);
    cor_R2_end = cor_R2(end, :);
    cor_R2_end(end) = [];
    [~, index_max] = max(cor_R2_end);
    
    % Step 3: Remove extreme outliers using 3-sigma criterion
    % Remove points outside mean ¡À 3 standard deviations
    index_abnorm1 = find(data_new(:, index_max) > (mean(data_new(:, index_max)) + 3 * std(data_new(:, index_max))));
    index_abnorm2 = find(data_new(:, index_max) < (mean(data_new(:, index_max)) - 3 * std(data_new(:, index_max))));
    index_abnorm_all1 = [index_abnorm1; index_abnorm2];
    data_new(index_abnorm_all1, :) = [];
    
    % Step 4: Prepare data for segment-wise analysis
    % Use the most correlated feature and target variable
    fitPoints = [data_new(:, index_max), data_new(:, end)];
    
    % Divide feature range into 10 segments (as per paper)
    nbin = 10;
    xpoint_bin = linspace(min(data_new(:, index_max)), max(data_new(:, index_max)), nbin);
    
    % Quadratic polynomial fitting (as per paper)
    fitFcn = polyfit(fitPoints(:, 1), fitPoints(:, 2), 2);
    ypoint_bin = polyval(fitFcn, xpoint_bin);
    
    % Visualization of global fit
    figure
    scatter(fitPoints(:, 1), fitPoints(:, 2))
    hold on
    plot(xpoint_bin, ypoint_bin, '--', 'LineWidth', 1.5)
    xlabel(label_index{1, index_max})
    ylabel(label_index{1, length(label_index)})
    title('Global Quadratic Fit for Key Feature vs Target')
    legend('Data points', 'Quadratic fit', 'Location', 'best')
    
    % Step 5: Segment-wise adaptive isolation forest detection
    % Dynamic contamination rate adjustment based on sample proportion
    ContaminationFraction_rate = 0.05;
    if size(data_new, 1) > 50000
        ContaminationFraction_rate = 0.02;
    elseif size(data_new, 1) > 80000
        ContaminationFraction_rate = 0.01;
    end
    
    norm_index_all_upper = [];
    norm_index_all_lower = [];
    norm_index_all = [];
    abnorm_index_all = [];
    
    % Process each segment independently (as per paper: 10 segments)
    for i = 1:nbin - 1
        % Extract samples within current segment
        index = find((fitPoints(:, 1) > xpoint_bin(i)) & (fitPoints(:, 1) < xpoint_bin(i + 1)));
        
        % Dynamic contamination rate adjustment based on sample density
        if length(index) > size(x1, 1) / nbin
            ContaminationFraction_rate1 = ContaminationFraction_rate / ((length(index) / size(x1, 1)) / (1 / nbin));
        else
            ContaminationFraction_rate1 = ContaminationFraction_rate;
        end
        
        y_data = fitPoints(index, end);
        mean_line_data = (ypoint_bin(i) + ypoint_bin(i + 1)) / 2;
        
        % Apply Isolation Forest on current segment
        [forest, tf_forest, s_forest] = iforest(y_data, ContaminationFraction=ContaminationFraction_rate1);
        index1 = index;
        index_abnorm = index1(tf_forest == 1);
        
        data_index_abnorm = fitPoints(index_abnorm, end);
        
        % Classify anomalies as upper or lower based on position relative to fit
        index_abnorm_upper = index_abnorm(data_index_abnorm > mean_line_data);
        index_abnorm_lower = index_abnorm(data_index_abnorm < mean_line_data);
        
        data_index_abnorm_up = fitPoints(index_abnorm_upper, end);
        
        % For upper anomalies, keep only those exceeding segment median
        index_abnorm_upper1 = index_abnorm_upper(data_index_abnorm_up > prctile(data_index_abnorm_up, 50));
        index_norm_upper1 = index_abnorm_upper(data_index_abnorm_up < prctile(data_index_abnorm_up, 50));
        
        index_abnorm = [index_abnorm_lower; index_abnorm_upper1];
        abnorm_index_all = [abnorm_index_all; index_abnorm];
        
        % Extract normal samples
        index_norm = [index1(tf_forest == 0); index_norm_upper1];
        norm_index_all = [norm_index_all; index_norm];
        
        % Extract boundary reference points (99th and 2nd percentiles)
        index_norm_upper = index1(fitPoints(index1, end) > prctile(fitPoints(index1, end), 99));
        index_norm_lower = index1(fitPoints(index1, end) < prctile(fitPoints(index1, end), 2));
        
        norm_index_all_upper = [norm_index_all_upper; index_norm_upper];
        norm_index_all_lower = [norm_index_all_lower; index_norm_lower];
    end
    
    % Step 6: Dynamic boundary construction using quadratic polynomial fitting
    % Upper boundary from 99th percentile points
    norm_index_up_data = [fitPoints(norm_index_all_upper, 1), fitPoints(norm_index_all_upper, end)];
    fitFcn_up = polyfit(norm_index_up_data(:, 1), norm_index_up_data(:, 2), 2);
    ypoint_bin_up = polyval(fitFcn_up, xpoint_bin);
    
    % Lower boundary from 2nd percentile points
    norm_index_lower_data = [fitPoints(norm_index_all_lower, 1), fitPoints(norm_index_all_lower, end)];
    fitFcn_low = polyfit(norm_index_lower_data(:, 1), norm_index_lower_data(:, 2), 2);
    ypoint_bin_low = polyval(fitFcn_low, xpoint_bin);
    
    % Step 7: Final anomaly determination with offset thresholds
    % Sample is anomalous if:
    % - Value exceeds upper boundary by 0.3 units, OR
    % - Value falls below lower boundary by 0.2 units
    input_norm_data = B_data;
    input_norm_data(index_abnorm_all1, :) = [];
    
    index_set = 1:size(fitPoints, 1);
    input_norm_data1 = input_norm_data;
    
    x_label_get = fitPoints(:, 1);
    y_label_get = fitPoints(:, 2);
    
    % Compute dynamic boundaries for all points
    y_label_get_lower = polyval(fitFcn_low, x_label_get);
    y_label_get_upper = polyval(fitFcn_up, x_label_get);
    
    % Apply offset thresholds (upper: +0.3, lower: -0.2)
    index_up_ubnorm = find(y_label_get > y_label_get_upper + 0.3);
    index_low_ubnorm = find(y_label_get < y_label_get_lower - 0.2);
    data_ubnorm2 = [index_up_ubnorm; index_low_ubnorm];
    abnorm_index = index_set(data_ubnorm2);
    
    % Final unique outlier indices
    abnorm_index_all1 = unique([abnorm_index']);
    abnorm_index_data = [fitPoints(abnorm_index_all1, 1), fitPoints(abnorm_index_all1, end)];
    
    % Remove outliers from data
    input_norm_data1(abnorm_index_all1, :) = [];
    y = input_norm_data1;
    
    % Step 8: Visualization of detection results (Figure 4 in paper)
    figure
    scatter(fitPoints(:, 1), fitPoints(:, 2), 'Color', [0.2353, 0.5176, 0.7725])
    hold on
    plot(xpoint_bin, ypoint_bin, '--', 'LineWidth', 1.5, 'Color', [0.2, 0.2, 0.2])
    hold on
    scatter(abnorm_index_data(:, 1), abnorm_index_data(:, 2), 'Color', [0.9725, 0.6039, 0.1922])
    hold on
    plot(xpoint_bin, ypoint_bin_low, '-', 'LineWidth', 1.5, 'Color', [0.9725, 0.6039, 0.1922])
    hold on
    plot(xpoint_bin, ypoint_bin_up, '-', 'LineWidth', 1.5, 'Color', [0.9725, 0.6039, 0.1922])
    xlabel(label_index{1, index_max})
    ylabel(label_index{1, length(label_index)})
    legend('Normal value', 'Data fit line', 'Anomaly value', 'Lower bound', 'Upper bound', ...
        'Location', 'best')
    title('Sliding Window Isolation Forest Outlier Detection Results')
    grid on
    
    % Display detected outlier indices
    disp("Indices of detected outliers:")
    disp(abnorm_index_all1')
    index_ab_unique = abnorm_index_all1';
    
else
    error('detect_label must be 5 for sliding window isolation forest method');
end

end